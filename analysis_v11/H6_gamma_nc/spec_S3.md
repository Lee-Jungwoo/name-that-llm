# S3 "v11 실험 H6": 묶음 크기에 따른 중심화 강도 γ(n_c) (코딩 → expq 실행 → 결과 수집)

너는 S3 "v11 실험 H6" 세션이다. 상위는 S2 "실험 설계 H6"(dispatch ctx_30cb40c0bf14)다.

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md`를 처음부터 끝까지 읽고 그대로 따른다. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`도 읽는다.
2. 설계 문서 `analysis_v11/H6_gamma_nc/design.md`. **설계(군, γ 함수, 시나리오, 지표, 판정 기준)를 바꾸지 않는다.** 설계대로 할 수 없으면 바꾸기 전에 S2에게 `ORCA orchestration ask`로 묻는다.
3. 기존 코드(읽기만): `analysis_v11/H1_assign/common.py`(import해서 씀: `load_oof`, `fast_clusters`, `topic_clusters`, `center_by_cluster`, `sinkhorn_balance`, `base_lp`, `bas`, `same_partition`, `CLUSTER_DISTANCE`, `SINKHORN`, `SINKHORN_MIN_ROWS`. import 시 노트북을 읽기만 한다), `analysis_v11/H1_assign/sim.py`(시나리오 17개, `clusters_for`, `apply_merge`, `make`, `size_stats`, `boot`. **import하면 맨 위에서 실행되므로 같은 코드로 옮겨 쓴다.** 난수 규칙 `default_rng([crc32(이름), seed])`를 바꾸지 않는다), `analysis_v11/H1_assign/logs/sim.log`(재현 기준), `out/v11_H1/sim_runs.csv`(seed별 `ba_BASE`), `analysis_v11/H1_assign/make_v11_H1.py`·`check_cell.py`(단계 B 참고).

## 저장소
`/home/ubuntu/develop/jungwoo/cau/26_2/name-that-llm` (main, 모든 세션이 같은 체크아웃). 새 파일은 모두 `analysis_v11/H6_gamma_nc/` 아래, 산출물은 `out/v11/H6/`(git 제외). **기존 파일은 고치거나 덮어쓰지 않는다** (`analysis_v10/`, `analysis_v4/`, `analysis_hard_pairs/`, `analysis_v11/`의 다른 가설 폴더, `data/`, `name_that_llm_v10.ipynb`, `out/v11_H1/`). 다른 가설 세션의 파일은 건드리지 않는다.

## 할 일 (단계 A: 시뮬레이션)
1. `analysis_v11/H6_gamma_nc/gamma_cell.py`: 노트북 셀에 그대로 넣을 코드. `GAMMA_FNS = {"const": ..., "G1": ..., "G2": ...}`와 `center_by_cluster_gamma(lp, clusters, gamma_fn, min_size=2, max_size=18)`. 묶음마다 `2 <= n <= 18`이면 `out[idx] = lp[idx] - gamma_fn(n) * lp[idx].mean(0)`(v10 `center_by_cluster`와 같은 식, γ만 n의 함수). γ 함수는 설계 2장 표 그대로: G1 = 0.5·(n−1)/n, G2 = 0.5 + 0.5·(n−2)/16. 참고 줄 R0/R25/R100은 상수 0 / 0.25 / 1.0.
2. `analysis_v11/H6_gamma_nc/sim_h6.py`: 설계 3~5장을 그대로 구현한다.
   - 재현 점검(설계 3.1절) 1~3을 먼저 찍는다. 1·2번이나 3번의 sim.log 비교가 어긋나면 `### H6 시뮬레이션 실패: 재현 점검` 줄을 찍고 종료 코드 2로 멈춘다. 3번의 CSV 비교만 어긋나면 멈추지 말고 로그에 적고 보고에 넣는다.
   - 군: BASE(H1 `base_lp`), G1, G2, R0, R25, R100. 같은 표본·같은 군집에서 모두 계산한다(표본마다 군집 한 번, H1처럼 캐시).
   - 로그에 설계 5장 1~7을 찍는다. 4장 조건 (1)~(5)는 군(G1, G2)마다 숫자와 참/거짓으로 찍고, 마지막에 4장 규칙에 따른 결론 후보 한 줄(채택 군 / 보류 / 기각)을 찍는다. (5)의 bootstrap은 설계 4장 정의(프롬프트 가중치 w_p, 1,000회, seed 0, 1.25 백분위수)를 따른다. 가중 BA가 이어 붙인 BA와 같은지 무작위 3회로 assert 한다.
   - 반복별 값 `out/v11/H6/sim_runs.csv`.
   - 끝 표시 `### H6 시뮬레이션 끝`. 예외로 끝나면 `### H6 시뮬레이션 실패`.
   - 옵션 `--R`(기본 20), `--scen`(일부만, 점검용)을 둔다. 짧은 점검(`--R 2 --scen m6,m3`, 몇 분)은 직접 돌려도 된다. 본 실행은 expq로만.
3. `analysis_v11/H6_gamma_nc/run_h6.sh`: `set -euo pipefail`, 시각 표시, `.venv/bin/python -I -W ignore analysis_v11/H6_gamma_nc/sim_h6.py`, 실패 시 `### H6 시뮬레이션 실패` (trap). 로그 `analysis_v11/H6_gamma_nc/logs/sim_h6.log`.
4. 실행은 expq에 맡긴다: `.venv/bin/python tools/exp_queue/expq.py submit --file <json>` (필드는 `tools/exp_queue/README.md`, PROTOCOL '## expq 요청' 절). kind `cpu`, `title` "v11 H6 γ(n_c) 시뮬레이션", `requester_name` "v11 실험 H6", **`requester_dispatch`에 네 dispatch id**(S2 id가 아니라 네 것), `cmd` "bash analysis_v11/H6_gamma_nc/run_h6.sh", `log` 위 경로, `est_mem_gb` 3, `est_cores` 1, `outputs` ["out/v11/H6/sim_runs.csv"], `done_marker` "### H6 시뮬레이션 끝", `fail_marker` "### H6 시뮬레이션 실패", `timeout_h` 2. **큐 반영 확인은 PROTOCOL '## S3의 큐 반영 확인'의 expq 1~4번을 그대로 한다**(작업 id 기록, 1분 안에 `out/orchestration/cpu_queue.md` 줄 확인, running이면 `ps`와 로그 증가 확인, done 뒤 산출물 시각·끝 표시·Traceback 없음 확인. 기다릴 때는 백그라운드 명령, orca 메일 폴링 금지). Colab은 쓰지 않는다(필요해지면 S4 `ctx_ea59e09f0ee3`에 보내고 `out/orchestration/requests.md`에 한 줄 기록하는 규칙을 따른다).
5. 결과 수집: `analysis_v11/H6_gamma_nc/result.md`에 표로 요약(숫자는 로그에서 그대로, 추측에는 "(추정)", 존댓말·짧은 문장·표).
6. 커밋: 자기 파일만(`gamma_cell.py`, `sim_h6.py`, `run_h6.sh`, `logs/sim_h6.log`, `result.md`. design.md·spec_S3.md는 S2 파일이라 커밋하지 않는다). `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, 푸시 직전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase` 후 다시). 커밋 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. `EXPERIMENTS.md`는 S2가 쓴다.
7. `worker_done`으로 보고한다(아래 '보고').

## 단계 B (S2가 send로 따로 지시할 때만)
판정이 채택이면 S2가 단계 B를 맡긴다. 그 전에는 노트북·커널을 만들지 않는다. 내용(설계 6장): `make_v11_H6.py <군>`으로 `name_that_llm_v11_H6.ipynb`(v10 셀 30의 `center_by_cluster`를 `gamma_cell.py`의 γ(n_c) 판으로, CFG에 `center_gamma` 키) 생성, `check_cell.py`로 노트북 셀 OOF 점검(m18 전체, m6 seed 0에서 시뮬레이션과 예측 완전히 같음), 비공개 커널 폴더 `analysis_v11/H6_gamma_nc/kernel/`(`"is_private": true`, 데이터·모델 소스는 `analysis_v11/H1_assign/kernel/kernel-metadata.json`과 같게, v10 가중치로 추론만). **커널 실행·push·제출은 하지 않는다.**

## 승인 규칙 (PROTOCOL '승인' 절)
- 사용자 승인이 필요한 일은 기존 파일 삭제(이 구조가 만들지 않은 파일을 지우거나 통째로 덮어쓰기) 하나뿐이다. 이 실험에서는 하지 않는다. 필요해 보이면 S2에게 `ask`로 올린다.
- Kaggle 제출은 S1이 정한다(이 실험은 제출하지 않는다).
- expq 데몬이 멈춘 것 같으면(`expq.py status`가 실행 중이 아님) 직접 띄우지 말고 S2에게 escalation으로 보고한다.

## 보고
- 중간 보고는 필요 없다. 질문은 `ORCA orchestration ask`, 막히면 `send --type escalation`.
- 끝나면 `worker_done`(--outcome succeeded; 실행이 실패해 결과가 없으면 failed). 본문은 한국어로 짧게: 재현 점검 1~3 결과, 시나리오 × 군 평균 BA와 평균 Δ(P·H), mvar Δ>0 비율, 조건 (1)~(5) 군별 숫자와 참/거짓, 로그의 결론 후보 줄, 결과 파일 위치, expq 작업 id, 커밋 해시. 숫자에는 양의 이름과 정의를 붙인다.
- 하위 에이전트(Agent 도구)나 하위 워커는 쓰지 않는다.
