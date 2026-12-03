# S3 "v14 실험 H31": D4P + H29 합치기 평가 (CPU)

너는 S3 "v14 실험 H31"이다. 상위는 S2 "실험 설계 v14-H31"(dispatch ctx_aa3c89ffa58b)이다. 너의 dispatch id는 Orca 머리말의 Dispatch ID다(expq `requester_dispatch`에 그것을 넣는다).

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지 — 그대로 따른다. 특히 'expq 요청 (CPU·Kaggle)', 'S3의 큐 반영 확인', '저장소 규칙', '보고 규칙'.
2. `out/orchestration/spec_v14.md`, 그리고 `/home/ubuntu/.orca/cli/bin/orca skills get orchestration`.
3. **설계: `analysis_v14/H31_d4p_push/design.md`** (S2, 결과 계산 전 커밋). 설계를 고치지 않는다. 설계와 다르게 해야 하면 멈추고 S2에 `ask`.
4. 본보기 코드(읽기·import·복사만, 고치지 않음): `analysis_v14/H29_small_push/`(`h29lib.py`, `sim_h29.py`, `h29_p0.py`, `run_h29.sh`, `result.md`), `analysis_v14/H24_group_push/h24lib.py`(`load_all`의 `GC4` = D4P nested G′), `analysis_v14/H19_pair_wide/h19lib.py`(`C4_LIST`, `redistribute_full` 등), `analysis_v14/H19_pair_wide/h19_eval.py`(SK bootstrap).

## 할 일
1. 파일은 모두 `analysis_v14/H31_d4p_push/` 아래에 만든다: `h31lib.py`, `sim_h31.py`(`sim_h29.py` 복사 후 군을 design 3장 6개로), `run_h31.sh`(단계 `selftest` = R3·R3b·R4·R5, `all` = 전체), `logs/`. 산출물은 `out/v14/H31/`.
   - 순서는 design 1.1: 게이트 → D4P → H29 → G2 → Sinkhorn(200 이상) → argmax. H31의 H29 단계는 **D4P 뒤 점수(GC4)로 S·n을 계산**한다.
   - H29 (k_f, a_f)는 `out/v14/H29/sel_d0.json`의 SEL 값을 읽어 쓴다(다시 고르지 않는다). D4P는 `h24lib.load_all()`의 `GC4`(nested T). `_full` 군은 k 9·a 3.0과 전체 OOF T(`h19lib.redistribute_full` 등, T gem 2, glm 1.5, fg53 1.5, fgfl 1.5인지 로그에 적기).
   - 표본은 H29 평가 표본과 같은 난수(새 난수 `crc32("h29_" + 이름)`, R 40, 19시나리오). `--oldseed` 모드(옛 난수, 17시나리오, R 20)는 R3b용.
2. 결과 계산 전에 코드를 커밋한다(자기 파일만). 그다음 expq `cpu` 작업 하나로 `bash analysis_v14/H31_d4p_push/run_h31.sh selftest && bash analysis_v14/H31_d4p_push/run_h31.sh all`(est_mem_gb 3, est_cores 2, timeout_h 2, done_marker·fail_marker 넣기). 스크립트는 `set -e`와 끝 표시 줄을 넣는다.
   - `all`은 새 표본 sim(design 4.1) + SK(4.2) + m18 OOF(4.3) + 옛 표본(4.4)을 내고, 로그 끝에 design 5장 P0-1 판별 줄과 `P0 통과` / `P0 거짓`, 그리고 P0 통과일 때 design 6장 C1·C2·C3·C7 값과 결론 규칙 줄(판정은 S2)을 찍는다.
3. **큐 반영을 직접 확인한다**(PROTOCOL 'S3의 큐 반영 확인'): submit 종료 코드·작업 id, 1분 안에 `out/orchestration/cpu_queue.md` 줄(요청자 id·명령·종류), running이면 `ps`·로그 크기, done이면 산출물 시각·끝 표시·Traceback 없음. 기다릴 때는 백그라운드 명령(`until grep -q ...; do sleep 60; done`)을 쓰고 orca 메일 폴링은 하지 않는다.
4. 재현 점검 design 8장 R1~R7 중 하나라도 어긋나면 멈추고 S2에 `ask`(또는 escalation)로 알린다.
5. `analysis_v14/H31_d4p_push/result.md`를 쓴다: 숫자는 로그에서 그대로, 표, 판정은 쓰지 않음("판정은 S2"). design 4장의 모든 표(시나리오별 6군, 차이 줄 8개, 상호작용 I, 쌍별 상위 10, 목표 4쌍 recall, SK 표, m18 OOF 표, 옛 표본 표), R1~R7 결과, 실행 정보(작업 id, 시각, 시간, 최대 RSS). **디스크(12-03 규칙)**: 삭제 후보와 크기를 표로 적는다(직접 지우지 않음).
6. design 7장 커널 준비는 **S2가 판정을 보내고 요청할 때만** 한다(채택 또는 S1 LB 확인 후보일 때). 그 전에는 하지 않는다. 커널 push·실행·제출은 하지 않는다.
7. 커밋(자기 파일만, `out/` 제외) 후 `worker_done`(succeeded; 숫자를 못 내면 failed): 본문에 P0 줄, C1·C2·C3·C7 값, H31·D4P·H29 Δ̄, R 점검 결과, result.md 경로.

## 규칙
- PROTOCOL 저장소 규칙: `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, `git add -A`·`.`·stash·reset 금지, 푸시 전 `git pull --ff-only --rebase=false`. 커밋 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- 다른 가설 파일(H19·H24·H29·v13-H1, `name_that_llm_v14_H29.ipynb`)은 고치지 않는다. design.md·spec 파일도 고치지 않는다.
- CPU·1GB 넘는 작업은 expq로(직접 백그라운드 실행 금지, 짧은 import 점검·문법 점검은 직접 해도 됨). Colab이 필요하면 S4 `ctx_ea59e09f0ee3` + `out/orchestration/requests.md`(이 실험은 필요 없음).
- 하위 에이전트(Agent 도구)는 쓰지 않는다. 숫자는 로그에서 그대로, 추측에는 "(추정)".
- 기존 파일 삭제·통째 덮어쓰기가 필요하면 S2에 `ask`.
