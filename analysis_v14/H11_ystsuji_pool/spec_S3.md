# S3 "v14 실험 H11" 스펙: n-gram 풀에 ystsuji 정제 행(Claude Code 5종 + maniceet GLM 2종) 더하기

너는 S3 "v14 실험 H11"이다. 상위는 S2 "실험 설계 v14-H11"(dispatch **ctx_1820e60af711**)이다. 네 dispatch id는 시작 안내(preamble)에 있다. 모든 요청 본문(expq는 `requester_dispatch`)에 **네 dispatch id**를 넣어라.

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지. 그대로 따른다. 특히 "expq 요청", "**S3의 큐 반영 확인**", "저장소 규칙", "보고 규칙". 단, 기준 수치는 v10이 아니라 **v11**이다(게이트 뒤 OOF BA 0.6427 커널 / 0.6420 로컬, 게이트 + Sinkhorn 0.6446, Public LB 0.610). 파일 위치는 `analysis_v14/H11_ystsuji_pool/`, 산출물 `out/v14/H11/`, 노트북이 필요하면 `name_that_llm_v14_H11.ipynb`, 실험 기록 이름은 "실험 14-H11"(EXPERIMENTS.md는 S2가 쓴다).
2. `out/orchestration/spec_v14.md` (v14 규칙).
3. `/home/ubuntu/.orca/cli/bin/orca skills get orchestration`.
4. **설계: `analysis_v14/H11_ystsuji_pool/design.md`** — 이것대로 구현한다. 추가 행과 점검(2장), 표본·가중치(3장), 군(4장), 재현 점검(4.1), P0(5장), 지표(6장), 판정 기준(7장). 고정값과 기준은 고치지 않는다. 판정은 S2가 한다. 설계와 다르게 해야 할 이유가 생기면 바꾸기 전에 S2에 `ask`.
5. 참고 구현(**복사해서 바꾼다**. 다른 가설 파일은 import·복사·읽기만, 고치지 않음):
   - **`analysis_v14/H7_matched_pool/`** (`design.md`, `spec_S3.md`, `result.md`, `h7_pool.py`, `h7_eval.py`, `sim_h7.py`, `run_h7.sh`): 같은 틀(n-gram 풀 표본을 바꿔 P0 → SK·bootstrap·G2 test 경로)이고 점검·P0·selftest까지 실제로 돌았다(R0~R8 통과, result.md). 그 위의 **`analysis_v14/H3_kimi_pool/`**(본 실행 진행 중)도 참고. 복사해서 `h11_pool.py`, `h11_eval.py`, `sim_h11.py`, `run_h11.sh`를 만든다. 바뀌는 곳:
     - 목표 라벨 → **7개 라벨**(claude-fable-5, claude-opus-4-6, claude-opus-4-8, claude-opus-5, claude-sonnet-5, glm-5.3, glm-5.3-flash). 나머지 11개 라벨은 v11 그대로.
     - `cmd_cand` 자리 → `cmd_add`: 설계 2장(두 파일, 라벨 상한 3,000, 점검 (1)~(6), 라벨별 1% 넘게 빠지면 `### H11 실패`로 멈추고 S2에 ask)으로 `out/v14/H11/add_rows.parquet`, 같은 점검으로 5장 저충실도 행 `out/v14/H11/lowfid_rows.parquet`를 만들고 D1을 출력.
     - `draw(seed, kind, fable)`: kind ∈ {C, Y, N, R, YQ}, fable ∈ {F2, F6}. C = 기본 표본(`sample_pool(5000, seed=s)`), Y = `pd.concat([base, ADD])`(설계 3장, 기본 행은 그대로), N·R = 설계 5장(R은 rng `default_rng(3000 + s)`), YQ = 설계 4장(v14-H7 `out/v14/H7/samples/Q0_target.parquet`의 fable-5·glm-5.3·glm-5.3-flash 행으로 기본 표본의 그 3개 라벨 행을 바꾸고 + ADD).
     - `pool_weights`: 설계 3장 3번(H3·H7과 같은 식, R0 = 88,107).
     - `cmd_p0`: 설계 5장. 6쌍 × {C, YF2, YF6, N, R} × s ∈ {0, 1} = 60회(프로세스 4개). 순서: C·YF2·YF6·N 먼저 → P0-sel로 fable 판 결정 → 그 판으로 R. 결과 `out/v14/H11/p0.json`(P0-sel 결과 `fable_variant` 포함). 끝에 "== P0 판정 입력" 절: P0-sel 값과 고른 판, P0-a, P0-b 값과 참/거짓, P0 참/거짓. YF2 − C와 YF6 − C도 둘 다 적는다.
     - `prepare`·`fit`은 `p0.json`의 `fable_variant`를 읽어 쓴다(없으면 실패).
     - 군: Y0, Y1(판정), YQ0(진단). C0·C1·V11은 H3·H7과 같은 파일(읽기만). 출력·캐시 `out/v14/H11/<군>/`, 입력 링크 `out/v14/H11/input_1118/`.
     - 평가·시뮬레이션: 군 이름만 → Y0·Y1·YQ0. 쌍 표는 **설계 5장 6쌍** + 6쌍 합 + 8쌍 합(v12 pair_table), 7개 라벨 recall, 손대지 않은 라벨은 **11개**(7개 밖). 사후 P0(n-gram 단독 6쌍 쌍 AUC·같은 프롬프트 짝 정확도), D6(YQ0 − Y0, YQ0 − C0), 부분 주장(fable · glm-5.3 + fable · flash SK 상호 오답 합).
     - 메모리: 표본이 약 106,500행(v14-H7 87,728행보다 약 21% 큼). prepare·fit 전 남은 메모리 확인 줄(H3과 같은 방식)을 그대로 둔다.
   - 그 밖 import만: `analysis_v12/H1_blend_w/h1lib.py`, `analysis_v11/H1_assign/common.py`, `analysis_pool/pool_oof.py`, `analysis_corpus/common.py`(`sample_pool`, `norm`), `analysis_v12/pair_table/pair_v10_v11.py`(`pair_stats`), `analysis_v12/AUG_pairs/eval_generated.py`(`binary_transfer`). `analysis_v11/H6_gamma_nc/gamma_cell.py`는 읽어서 exec만(H3·H7과 같음).
   - `tools/exp_queue/README.md`(expq 요청 형식).

## 1단계: 코드와 가벼운 점검
1. `h11_pool.py` 하위 명령: `add`, `check`(설계 4.1 R0·R2·R3·R4 + 결정성; F2·F6 두 판 모두), `repro`(R5), `p0`, `prepare <군>`, `fit <군>`. 끝·실패 표시는 `### H11 …`.
2. `h11_eval.py`: 설계 6장 전부, R1·R7·R8. 출력 끝 "== 판정 입력" 절에 설계 7장 C1, C4, C5, 기각 규칙(Δ_SK ≤ 0), "쌍 AUC는 올랐는데 BA가 안 오름", 부분 주장의 값과 참/거짓. 저장 `out/v14/H11/scores.npz`. 끝 `### H11 평가 끝` / 실패 `### H11 평가 실패`. 재현 점검(R7 제외)이 어긋나면 종료 코드 2. `--selftest`(Y0 = YQ0 = C0, Y1 = C1 → 모든 Δ 정확히 0), `--quick`. YQ0 OOF가 없으면 YQ0 줄만 "없음"으로 두고 진행.
3. `sim_h11.py`: R6 먼저. "== 판정 입력"에 C2·C3 값과 참/거짓, 기각 규칙(Δ̄ < −0.0020), m18 6쌍 상호 오답. `out/v14/H11/sim_runs.csv`. 끝 `### H11 시뮬레이션 끝` / `### H11 시뮬레이션 실패`. `--selftest`.
4. `run_h11.sh`(H7 `run_h7.sh` 틀): 인자 `check`면 add → check → repro → p0 → `h11_eval.py --selftest --quick` → `sim_h11.py --selftest`, 마지막 줄 `### H11 check 끝`. 인자 없으면 `out/v14/H11/p0.json`에서 P0가 참인지 먼저 확인(거짓이면 `### H11 실패 (P0 거짓)`, 종료 코드 3) → prepare·fit Y0 → Y1 → YQ0 → `h11_eval.py` → `sim_h11.py`, 마지막 줄 `### H11 끝`. YQ0의 prepare·fit이 실패해도 평가·시뮬레이션은 Y0·Y1로 진행하고 로그에 적는다.
5. 큰 계산(풀 텍스트 읽기, 벡터화, fit, binary_transfer)은 로컬에서 직접 돌리지 말고 expq로. 로컬은 `python -m py_compile` 정도.

## 2단계: 실행 (모두 expq `cpu`, GPU 없음)
| 순서 | 작업 | cmd | est_mem_gb | est_cores | timeout_h |
|:-:|---|---|---|---|---|
| 1 | 점검 + P0 + selftest (약 30분 추정) | `bash analysis_v14/H11_ystsuji_pool/run_h11.sh check` | 8.5 | 4 | 2 |
| 2 | 본 실행 (약 2.3시간 추정) | `bash analysis_v14/H11_ystsuji_pool/run_h11.sh` | 9.5 | 4 | 6 |

- 1번이 통과(`### H11 check 끝`, Traceback 없음, R 점검 모두 통과)한 뒤:
  - **P0 거짓이면 2번을 내지 않는다.** 바로 3단계 보고(P0 표 + 점검 결과)로 간다.
  - P0 참이면 2번을 낸다.
- 공통: `requester_name` "v14 실험 H11", `requester_dispatch` = **네 dispatch id**, `log`는 작업마다 다른 경로(`analysis_v14/H11_ystsuji_pool/logs/run_h11_check.log`, `logs/run_h11.log`), `outputs`, `done_marker`, `fail_marker`.
- 작업마다 PROTOCOL 'S3의 큐 반영 확인: expq'를 그대로 한다(submit 종료 코드와 작업 id, 1분 안에 `cpu_queue.md` 줄, running이면 `ps`·로그 크기, done 뒤 산출물 시각·끝 표시·Traceback 없음). 기다릴 때는 백그라운드 명령을 쓰고 orca 메일 폴링은 하지 않는다. 다른 가설의 무거운 작업이 먼저 돌면 기다린다.
- 판정이 기각 쪽이어도 평가·시뮬레이션은 끝까지 돌리고 그대로 보고한다(판정은 S2).

## 3단계: 보고
1. `analysis_v14/H11_ystsuji_pool/result.md`: 실행 정보(expq 작업 id·시간·최대 메모리, 확인 내용, 입력 파일 md5), D1(2장 점검 단계별 행 수, 라벨·출처별 단어 수·em dash 비율, 더한 행의 프롬프트 겹침 비율), 재현 점검 표(R0~R8, 결정성, selftest), **P0 표**(6쌍 × C·YF2·YF6·N·R × 시드, 쌍 AUC·짝 정확도, P0-sel, P0-a, P0-b), (본 실행이 있으면) 군별 표(M0, M1, M2, SK, fold별 SK), 판 효과 Δ 표(Y0 − C0, Y1 − C1, 판 효과, 시드 잡음, YQ0 − Y0, YQ0 − C0, Y0 − V11), 6쌍 표(게이트 뒤, SK, m18), 8쌍 표, 7개 라벨 recall, test 경로 표(시나리오별 Δ, Δ̄, P7 최솟값), 사후 P0, D3~D6, 판정 입력 표. 숫자는 로그에서 그대로. 결론은 쓰지 말고 "판정은 S2". 추측에는 "(추정)".
2. 커밋: 자기 파일만(`analysis_v14/H11_ystsuji_pool/`의 코드·`run_h11.sh`·`result.md`·`logs/`). `git add <경로들>` 뒤 `git commit -m "<한국어 메시지>" -- <경로들>`, 메시지 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. 푸시 전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase`). `out/`은 커밋하지 않는다. design.md·spec_S3.md는 S2 파일이라 건드리지 않는다.
3. `worker_done`(--outcome succeeded, 실행이 끝났으면 P0 거짓이어도 succeeded)으로 S2에 보고: 본문은 한국어로 짧게 — P0-sel 판, P0-a·P0-b 값, (있으면) Δ_SK·P·fold, Δ̄, P7 최솟값, C5, YQ0 − Y0, result.md 경로, 커밋 해시. 코드·환경 문제로 끝내지 못하면 `--outcome failed`.
4. 막히면 `send --type escalation`, 질문은 `ask`. 하위 에이전트(Agent 도구)는 쓰지 않는다. 다른 가설 세션 파일은 건드리지 않는다.
5. 채택일 때 설계 9장(커널 준비)은 **S2가 따로 지시할 때만** 한다.
