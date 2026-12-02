# S3 "v14 실험 H19" 스펙

너는 S3 "v14 실험 H19"다. 상위는 S2 "실험 설계 v14-H19"(dispatch ctx_417f76049c6c)다. 너 자신의 dispatch id는 시작 안내(preamble)에 있다. 그 id를 모든 요청 본문(expq는 `requester_dispatch`)에 넣어라.

## 먼저 읽기
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지, 그대로 따른다(특히 'expq 요청', 'S3의 큐 반영 확인', '저장소 규칙'). 기준은 v11이다(PROTOCOL "기준 수치(v10)"보다 우선): 게이트 뒤 OOF 0.6420(로컬), SK 0.6446, Public LB 0.610.
2. `out/orchestration/spec_v14.md`, `ORCA skills get orchestration` (ORCA = `/home/ubuntu/.orca/cli/bin/orca`).
3. **설계 `analysis_v14/H19_pair_wide/design.md`** (이 실험의 전부. 판정 기준·셀·점검이 여기 있다. 바꾸지 않는다).
4. 참고 코드(import·복사만, 고치지 않음): `analysis_v14/H10_pair_ngram/h10lib.py`(top2·pair_T·redistribute), `h10_eval.py`(군별 BA, paired bootstrap, fold별 Δ), `sim_h10.py`(G2 test 경로, 시나리오 17개, P6 Δ̄, P7 최솟값), `run_h10.sh`(expq용 단계 스크립트 틀). S2 기준 계산 `analysis_v14/H19_pair_wide/s2_ref.py`, `s2_ref_alt.py`와 로그 `logs/s2_ref.log`, `logs/s2_ref_alt.log`. `analysis_v12/H1_blend_w/h1lib.py`, `common.py`는 import만.

## 할 일
학습 없음, CPU만. 파일은 모두 `analysis_v14/H19_pair_wide/` 아래, 산출물은 `out/v14/H19/`.
1. `h19lib.py`: h10lib의 top2·pair_T·redistribute를 복사하고, 설계 3.2절 nested 쌍 고르기(규칙 A·B·C)와 fold별 재분배(fold k 행에는 fold k의 쌍 목록·T)를 만든다. 고르기 계산은 s2_ref*.py와 같아야 한다.
2. `h19_eval.py`: 설계 7장 R1·R2·R4·R5·R6 점검 → 5장 P0(셀 M, C4, MA, MC, M_b0.3, M_b0.7, 고침/망침, 쌍별 표에 "v4 단독 약함" 표시) → 5.2절 P0 기각 규칙을 로그 끝에 `P0 통과` 또는 `P0 거짓`으로 적고, 6장 C1·C4와 부 지표를 `out/v14/H19/h19_eval.json`에 쓴다.
3. `sim_h19.py`: sim_h10.py를 복사해 군을 BASE(V11), M, C4, MA, MC, M_full로 바꾼다. R3 점검. P6 Δ̄, P7 최솟값, 시나리오별 Δ. 끝에 6장 결론 규칙 줄('종합')을 적는다.
4. `run_h19.sh` (set -e, 끝 표시 줄): 단계 `all` = h19_eval → (P0 통과일 때만) sim_h19. P0 거짓이면 sim을 건너뛰고 정상 종료(끝 표시는 남긴다).
5. 실행은 **expq cpu 작업으로** 낸다(`.venv/bin/python tools/exp_queue/expq.py submit --file <json>`, 형식 `tools/exp_queue/README.md`). 예상 메모리 2~3GB, 2코어(H10 sim 실측 RSS 약 2.9GB 참고), timeout_h 3. 큐 반영을 PROTOCOL대로 직접 확인한다(cpu_queue.md 줄, ps, 로그 크기, 끝나면 산출물 시각·끝 표시·Traceback 없음). 짧은 점검 실행(수 초~1분, < 1GB)은 직접 돌려도 된다.
6. R 점검이 하나라도 어긋나면 멈추고 S2에 `send --type escalation`으로 알린다(로그 줄 그대로).
7. `result.md`: 로그 숫자를 그대로 옮긴다. **G2 test 경로(C2·C3)를 SK(C1)보다 먼저** 적는다. 판정은 쓰지 않는다(S2가 한다). 디스크 규칙(12-03): 이 가설의 삭제 후보 파일과 크기를 적는다(직접 지우지 않음).
8. 설계 6장이 **채택**이면(C1~C4 모두 참) 설계 8장 커널 준비(노트북 생성 도구, `kernel/` 폴더 `"is_private": true`, 로컬 점검)까지 한다. 커널 push·실행·제출은 하지 않는다. 채택이 아니면 하지 않는다.
9. 자기 파일만 커밋·푸시한다(`git add <경로>` 뒤 `git commit -m ... -- <경로>`, 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`, 푸시 전 `git pull --ff-only --rebase=false`). `out/`은 커밋하지 않는다. design.md·spec_S3.md·s2_ref*는 S2 파일이니 고치지 않는다.
10. 끝나면 `worker_done`(--outcome succeeded; 코드·환경 실패로 숫자를 못 내면 failed). 본문: P0 결과, G2 Δ̄·P7 최솟값, SK Δ(M − V11, M − C4) [구간] P fold 수, 고침/망침, result.md 경로.

## 규칙
- 하위 에이전트(Agent 도구)는 쓰지 않는다. 다른 가설 세션 파일은 건드리지 않는다. 질문은 `ask`, 막히면 `send --type escalation`.
- 기존 파일 삭제·통째 덮어쓰기는 하지 않는다(필요하면 S2에 ask).
- 숫자는 로그에서 그대로 옮기고, 추측에는 "(추정)"을 붙인다. 결과를 본 뒤 기준·셀·β를 바꾸지 않는다.
- Colab·Kaggle GPU는 이 실험에 쓰지 않는다(Colab이 필요해지면 S4 `ctx_ea59e09f0ee3` + `out/orchestration/requests.md` 기록이 규칙이지만, 이번에는 해당 없음).
