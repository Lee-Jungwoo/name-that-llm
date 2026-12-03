# S3 "v14 실험 H29" 스펙

너는 S3 "v14 실험 H29"다. 상위는 S2 "실험 설계 v14-H29"(dispatch ctx_577eb2913e59)다. 너 자신의 dispatch id는 시작 안내(preamble)에 있다. 그 id를 모든 요청 본문(expq는 `requester_dispatch`)에 넣어라.

## 먼저 읽기
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지, 그대로 따른다(특히 'expq 요청', 'S3의 큐 반영 확인', '저장소 규칙'). 기준은 v11이다(PROTOCOL "기준 수치(v10)"보다 우선): 게이트 뒤 OOF 0.6420(로컬), SK 0.6446, Public LB 0.610.
2. `out/orchestration/spec_v14.md`, `ORCA skills get orchestration` (ORCA = `/home/ubuntu/.orca/cli/bin/orca`).
3. **설계 `analysis_v14/H29_small_push/design.md`** (이 실험의 전부. 보정 식·후보·nested 선택·새 난수 표본·군·P0·판정·점검이 여기 있다. 바꾸지 않는다).
4. 참고 코드(import·복사만, **고치지 않음**):
   - `analysis_v14/H24_group_push/h24lib.py` (`load_all`, `neighbor_sum`, `path_lp`, `apply`, `Sampler`) — import.
   - `analysis_v14/H24_group_push/sim_h24.py` → `sim_h29.py`의 바탕(복사). `h24_p0.py`(m18 경로·bootstrap·fold별 Δ 방식) 참고.
   - `analysis_v14/H24_group_push/result.md` (H24 숫자·R 점검 결과), `out/v14/H24/fits_d0.npz` (`A_S`, S24k 군의 a).
   - `analysis_v12/H1_blend_w/h1lib.py`, `analysis_v11/H1_assign/common.py`, `analysis_v11/H6_gamma_nc/gamma_cell.py`(exec만).

## 할 일
CPU만. 파일은 모두 `analysis_v14/H29_small_push/` 아래, 산출물은 `out/v14/H29/`.
1. `h29lib.py`: 설계 3.1 보정(크기 제한 n_i ≤ k, 행마다 fold별 (k, a)), 3.2 후보 19개(순서 고정), 3.4 학습 표본(`tr29_`, seed 0~9, draw 0·1·2)과 평가 표본 난수(`h29_`, R 40) 규칙, 3.3 nested 선택(J_f = 학습 시나리오 8개의 fold ≠ f 지문 BA 단순 평균, 동률이면 순서 앞), 4장 군별 후보 집합(SEL, K3·K6·K9, ALLK, S24k).
2. `h29_p0.py`: R1·R4·R5·R6·R7, nested 선택(draw 0·1·2 → `out/v14/H29/sel_d{0,1,2}.json`; fold별 후보 19개 J_f 표·시나리오별 BA·고른 (k_f, a_f)·(k, a)_full을 로그에), 설계 6장 P0 짧은 실행(m6·m3·mvar, R 40, 새 난수, BASE·SEL·ALLK·S24k), 5.3 m18 OOF 표. 로그 끝에 P0-a/b 판별 줄과 `P0 통과` 또는 `P0 거짓`.
3. `sim_h29.py`: sim_h24.py를 복사해 군을 설계 4장으로, 난수를 3.4 평가 표본으로, 시나리오에 `merge_m6_f0.3`·`merge_m3_f0.3`(그룹 H) 추가. 5.1 전부(P(Δ̄ > 0) 포함, 작은 묶음 평균 Δ, H 6개 최솟값, 추가 차이, m6·m3 쌍별 상위 10, 라벨별 recall Δ), 5.2 옛 표본 비교. 옵션 `--oldseed`(옛 난수 `crc32(이름)`, seed 0~19, 원래 17시나리오 → R3 302개 비교), `--selftest`(모든 후보 ZERO → R2). 끝에 설계 7장 C2·C3·C5·C6 줄과 결론 규칙 줄('종합').
4. `run_h29.sh` (set -e, 끝 표시 줄): 단계 `selftest`(R2: p0·sim이 모두 Δ 0, R3: `--oldseed --selftest`로 BASE 302개) / `all` = p0 → (로그에 `P0 통과`일 때만) sim(새 난수 본 실행) → sim `--oldseed`(5.2 참고). P0 거짓이면 sim을 건너뛰고 정상 종료(끝 표시는 남긴다).
5. 실행은 **expq cpu 작업으로** 낸다(`.venv/bin/python tools/exp_queue/expq.py submit --file <json>`, 형식 `tools/exp_queue/README.md`). 예상 메모리 3GB, 2코어, timeout_h 3. `selftest`와 `all`을 하나의 cmd로 이어도 된다. 큐 반영을 PROTOCOL대로 직접 확인한다(cpu_queue.md 줄, ps, 로그 크기, 끝나면 산출물 시각·끝 표시·Traceback 없음). 짧은 점검 실행(수 초~1분, < 1GB)은 직접 돌려도 된다.
6. R 점검이 하나라도 어긋나면 멈추고 S2에 `send --type escalation`으로 알린다(로그 줄 그대로).
7. **코드는 결과 계산 전에 커밋한다**(커밋 해시를 result.md에 적음).
8. `result.md`: 로그 숫자를 그대로 옮긴다. 순서: P0 → G2 test 경로(C2·C3·C5·C6) → 진단 군 → 5.2·5.3 → 선택 표 → R 점검 → 디스크. 판정은 쓰지 않는다(S2가 한다). 디스크 규칙(12-03): 이 가설의 삭제 후보 파일과 크기를 적는다(직접 지우지 않음).
9. 설계 7장이 **채택**이면 9장 커널 준비(노트북 `name_that_llm_v14_H29.ipynb` 생성 도구, `kernel/` 폴더 `"is_private": true`, 로컬 OOF 점검)까지 한다. 커널 push·실행·제출은 하지 않는다. 채택이 아니면 하지 않는다.
10. 자기 파일만 커밋·푸시한다(`git add <경로>` 뒤 `git commit -m ... -- <경로>`, 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`, 푸시 전 `git pull --ff-only --rebase=false`). `out/`은 커밋하지 않는다. design.md·spec_S3.md는 S2 파일이니 고치지 않는다. EXPERIMENTS.md도 S2가 쓴다.
11. 끝나면 `worker_done`(--outcome succeeded; 코드·환경 실패로 숫자를 못 내면 failed). 본문: P0 결과(m6·m3·mvar Δ, 고침/망침), 고른 (k_f, a_f), C2 Δ̄·P, P7 최솟값, 작은 묶음 평균 Δ, H 6개 최솟값, ALLK·S24k·SEL_or 비교, 옛 표본 비교, result.md 경로.

## 규칙
- 하위 에이전트(Agent 도구)는 쓰지 않는다. 다른 가설 세션 파일(H24 포함)은 건드리지 않는다. 질문은 `ask`, 막히면 `send --type escalation`.
- 기존 파일 삭제·통째 덮어쓰기는 하지 않는다(필요하면 S2에 ask).
- 숫자는 로그에서 그대로 옮기고, 추측에는 "(추정)"을 붙인다. 결과를 본 뒤 기준·후보·격자·시나리오·난수를 바꾸지 않는다.
- 실행 큐: CPU·Kaggle 커널·1GB 넘는 작업은 expq. Colab은 이 실험에 쓰지 않는다(필요해지면 S4 `ctx_ea59e09f0ee3` + `out/orchestration/requests.md` 기록이 규칙이지만 이번에는 해당 없음). GPU는 쓰지 않는다.
