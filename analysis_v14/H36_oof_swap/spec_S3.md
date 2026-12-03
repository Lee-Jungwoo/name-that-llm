# S3 "v14 실험 H36": 기존 5 fold OOF로 블렌드 한 자리 교체 nested 탐색 (CPU만)

너는 S3 "v14 실험 H36" 세션이다. 상위는 S2 "실험 설계 v14-H36"(dispatch ctx_d0e0c332c57b)이다. 네 dispatch id는 Orca가 준 preamble에 있다(아래 "자기 dispatch id").

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지. 그대로 따른다(특히 'expq 요청', 'S3의 큐 반영 확인', '저장소 규칙', '보고 규칙').
2. `out/orchestration/spec_v14.md`.
3. `/home/ubuntu/.orca/cli/bin/orca skills get orchestration` (ORCA = `/home/ubuntu/.orca/cli/bin/orca`).
4. **설계 `analysis_v14/H36_oof_swap/design.md` 전부.** 이 설계대로만 한다. 설계의 후보 규칙(2장), nested 절차(3장), 판정 기준(5장)은 바꾸지 않는다. 설계가 모호하거나 맞지 않으면 S2에 `ask`로 묻는다.
5. 참고 코드: `analysis_v14/H25_8b_swap/h25_eval.py`, `sim_h25.py`, `run_h25.sh`, `result.md`(같은 틀, 교체 1개판). `analysis_v12/H1_blend_w/h1lib.py`, `analysis_v11/H1_assign/common.py`, `analysis_v12/H4_lora_seed_avg/h4lib.py`, `analysis_v11/H6_gamma_nc/`는 import·exec만 한다. 다른 가설 파일은 import·복사만 하고 고치지 않는다.

## 기준 (v11)
게이트 뒤 OOF BA 0.6427(커널) / 0.6420(로컬 h4_eval), SK 0.6446, Public LB 0.610. 구성: v8 n-gram + LoRA v9 + DeBERTa H4 + 블렌드 0.6/0.2/0.2 + 회사 게이트 + G2 γ(n_c).

## 할 일
1. **후보 점검** `h36_cands.py` (설계 2장): 후보마다 A1~A6, 단독 BA(M0), test 경로(가중치 위치·형태, 커널 추론 방식, 추론 시간 추정과 근거 줄) → 집합 M·R 표. fold 키가 없는 파일(n-gram, D_V7)은 만든 코드·로그에서 fold 근거 줄을 찾아 적고, 없으면 뺀다. L_GEM·L_GEMs 가중치는 WSL에서 **읽기만** 확인한다(`ssh -o BatchMode=yes linux@6p-wsl ls -la /home/linux/jw/name-that-llm/out/v14/H6/` 등. 아무것도 지우거나 쓰지 않는다). N_SRC·N_CENT는 출처를 EXPERIMENTS·코드에서 찾아 적는다. 표를 `logs/h36_cands.log`와 `out/v14/H36/cands.json`에 쓴다.
   - 점검 결과로 M·R이 정해지면, 평가 전에 표를 S2에 `send --type status`(본문에 M·R 이름 목록과 뺀 후보·이유)로 한 번 알리고 **답을 기다리지 않고** 진행한다.
2. **평가 코드** `h36_eval.py`·`sim_h36.py`(또는 한 파일) + `run_h36.sh`: 설계 3장 절차(바깥 fold마다 nested 온도·엄격 nested 특화 LR, 안쪽 행만으로 만든 P 6개 시나리오의 G2 Δ̄로 고르기, 이어 붙인 NEST·BASE_N의 SK와 G2 경로 17개 시나리오), 3.3 참고들, 4장 지표, 4.1 점검 R1~R8. `--selftest`(R6), `--plant`(R7) 옵션. 로그 끝에 "P0 판정 입력" 합본 블록(C1~C5 각 값과 참/거짓, 기각 규칙 항)을 찍고 끝 표시 줄 `### H36 평가 끝`(실패 시 `### H36 평가 실패`)을 넣는다.
   - **결과 계산 전에 코드를 커밋·푸시한다**(자기 파일만). 커밋 해시를 result.md에 적는다.
3. **실행은 expq** (`.venv/bin/python tools/exp_queue/expq.py submit --file <json>`, 형식 `tools/exp_queue/README.md`): kind `cpu`, `requester_name` "v14 실험 H36", **`requester_dispatch` = 자기 dispatch id**, `cmd`는 `bash analysis_v14/H36_oof_swap/run_h36.sh <모드>`, `log`는 작업마다 다른 경로, `est_mem_gb` 3, `est_cores` 2, `timeout_h` 3, `done_marker`/`fail_marker`, `outputs`. 순서: 후보 점검 → selftest(R6·R7·R8) → 본 평가. 스크립트는 `set -e`와 끝 표시 줄.
   - PROTOCOL 'S3의 큐 반영 확인' 1~4를 직접 한다(작업 id 기록, cpu_queue.md 줄 확인, ps·로그 증가, done 뒤 산출물·끝 표시·Traceback 없음 확인). 기다릴 때는 백그라운드 `until grep ...; do sleep 60; done`만 쓰고 orca 메일 폴링은 하지 않는다.
   - 본 평가가 CPU 2시간을 넘을 것 같으면(selftest 시간으로 추정) 반복 수를 줄이지 말고 먼저 S2에 `ask`로 묻는다.
4. R1~R8 중 하나라도 어긋나면 본 평가를 멈추고 S2에 `send --type escalation`(어긋난 값 그대로).
5. **result.md** (`analysis_v14/H36_oof_swap/result.md`): H25 result.md 형식. 실행 정보(작업 id, 시간, RSS, 커밋), 후보 표(M·R, 뺀 것과 이유, test 경로·추론 시간 표), 재현 점검 표, 바깥 fold별 고른 구성과 안쪽 Δ̄ 상위 5개, NEST − BASE_N과 NEST − V11의 SK(Δ, 구간, P, fold별)·G2(Δ̄, P7 시나리오별, 최솟값, bootstrap), 고침/망침, 4쌍, 3.3 참고 표들, "P0 판정 입력" 블록 그대로. **숫자는 로그에서 그대로 옮기고, 추측에는 "(추정)"**. 판정은 쓰지 않는다(S2가 함).
   - 디스크(12-03 규칙): 이 가설이 만든 지울 후보(selftest 산출물·캐시)와 크기를 result.md에 적는다. 직접 지우지 않는다. 기존 파일 삭제가 필요하면 S2에 묻는다.
6. result.md와 코드·로그(자기 파일만)를 커밋·푸시한다: `git add <경로들>` 뒤 `git commit -m "<한국어>" -- <경로들>`, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. 푸시 직전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase`). `git add -A`·`git add .`·stash·reset·`checkout -- .` 금지. `out/`은 커밋하지 않는다.
7. 끝나면 S2에 `worker_done`(--outcome succeeded, 본문 한국어: 결과 위치 → P0 판정 입력 핵심 숫자 표 → 남은 것). 실패면 --outcome failed.

## 파일 위치
- 코드·로그·문서: `analysis_v14/H36_oof_swap/` (노트북이 필요하면 `name_that_llm_v14_H36.ipynb`, 이번에는 필요 없을 것).
- 산출물: `out/v14/H36/` (git 제외). 다른 실험 out/은 읽기만.

## 규칙
- CPU만 쓴다. GPU·Colab·Kaggle 커널·제출은 하지 않는다(Colab이 필요해지면 S4 `ctx_ea59e09f0ee3`에 요청하고 `out/orchestration/requests.md`에 기록해야 하지만, 이 실험은 필요 없다).
- 하위 에이전트(Agent 도구)와 helper worker를 쓰지 않는다.
- 기존 파일(이 구조가 만들지 않은 것)을 지우거나 통째로 덮어쓰지 않는다.
- 질문은 `ORCA orchestration ask`, 막히면 `send --type escalation`. 중간 보고는 1번 status 한 번만.
