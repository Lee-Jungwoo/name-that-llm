# S3 "v14 실험 H34" 스펙

너는 S3 "v14 실험 H34"다. 상위는 S2 "실험 설계 v14-H34"(dispatch ctx_9345ddf220aa)다. 너 자신의 dispatch id는 시작 안내(preamble)에 있다. 그 id를 모든 요청 본문(expq는 `requester_dispatch`)에 넣어라.

## 먼저 읽기
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지, 그대로 따른다(특히 'expq 요청', 'S3의 큐 반영 확인', '저장소 규칙'). 기준은 v11이다(PROTOCOL "기준 수치(v10)"보다 우선): 게이트 뒤 OOF 0.6420(로컬), SK 0.6446, Public LB 0.610.
2. `out/orchestration/spec_v14.md`, `ORCA skills get orchestration` (ORCA = `/home/ubuntu/.orca/cli/bin/orca`).
3. **설계 `analysis_v14/H34_big_soft/design.md`** (이 실험의 전부. 할당 식·후보·선택 규칙·표본·군·P0·판정·점검이 여기 있다. 바꾸지 않는다).
4. 참고 코드(import·복사만, **고치지 않음**):
   - `analysis_v14/H29_small_push/h29lib.py`(`correct`, `sizes`, `eval_rng`, `load_picks` 방식), `sim_h29.py` → `sim_h34.py`의 바탕(복사), `h29_p0.py`(선택·P0·m18 표 방식), `run_h29.sh`(실행 틀), `result.md`(숫자 형식). `out/v14/H29/sel_d0.json`(H29 fold별 (k, a)), `out/v14/H29/sim_runs.csv`(R8).
   - `analysis_v14/H24_group_push/h24lib.py` (`load_all`, `neighbor_sum`, `path_lp`, `Sampler`) — import.
   - `analysis_v11/H1_assign/assign_cell.py`(`hungarian_capped`, `capped_sinkhorn`), `common.py`(`variant_pred`, R5) — import·exec만.

## 할 일
CPU만. 파일은 모두 `analysis_v14/H34_big_soft/` 아래, 산출물은 `out/v14/H34/`.
1. `h34lib.py`: 설계 3.1 할당(BASE 경로 L 뒤, n_c ≥ k_big 묶음만 SOFT `capped_sinkhorn(L_c/τ, ⌈n_c/18⌉, 50)` 또는 HARD `hungarian_capped`; fold별 매개변수는 "매개변수마다 표본 전체 계산 → 지문은 자기 fold 값"), 3.2 후보와 순서(SOFT 10, HARD 4, SOFT_ALL 4), 3.4 학습 표본(`tr34_`, 11시나리오, seed 0~9, draw 0·1·2; merge_m6_f0.3·merge_m9_f0.3·merge_m12_f0.3 학습 표본 만들기 포함), 3.3 선택 규칙(가능 = min_s Δ_s ≥ −0.002, 그중 mean_s Δ_s 최대, 동률이면 순서 앞; SEL_nc는 제약 없음), 4장 군.
2. `h34_p0.py`: R1·R4·R5·R6, nested 선택(draw 0·1·2 → `out/v14/H34/sel_d{0,1,2}.json`; fold별 후보 표(시나리오별 Δ_s·mean·min·가능 여부)·고른 값·full을 로그에), 설계 6장 P0(평가 표본 P6 + W0.3, BASE·SEL·HARD; P6 Δ̄, W0.3 시나리오별 Δ, 반복 평균 고침/망침), 5.3 m18 OOF 표. 로그 끝에 P0-a/b 판별 줄과 `P0 통과` 또는 `P0 거짓`.
3. `sim_h34.py`: sim_h29.py를 복사해 군을 설계 4장으로, 시나리오에 새 3개(`merge_m6_f0.1`, `merge_m12_f0.1`, `merge_m12_f0.3`) 추가, 그룹 P·H·W·S(설계 5.1 표). 5.1 전부(P(Δ̄ > 0), P7·H·W0.3·W0.1·판정 전체 17 최솟값, 켜진 지문 비율·섞인 묶음 비율, 짝 차이, 쌍별 상위 10, 라벨별 recall Δ), R7·R8, 5.2 옛 표본(`--oldseed`, R3). `--selftest`(모든 후보 ZERO → R2). 끝에 설계 7장 C2·C3·C4 줄, H29와 합친 판(H29+SEL − BASE, H29+SEL − H29) C2·C3·C4 줄, 결론 규칙 줄('종합').
4. `assign34_cell.py`, `check34_cell.py`: 설계 9장 그대로(묶음 크기 분포 로그 줄 포함). 노트북·kernel 폴더·push·제출은 하지 않는다.
5. `run_h34.sh` (set -e, 끝 표시 줄): 단계 `selftest`(R2·R3) / `all` = p0 → (로그에 `P0 통과`일 때만) sim(새 난수 본 실행) → sim `--oldseed` → check34_cell. P0 거짓이면 sim을 건너뛰고(check34_cell은 돌려도 됨) 정상 종료(끝 표시는 남긴다).
6. 실행은 **expq cpu 작업으로** 낸다(`.venv/bin/python tools/exp_queue/expq.py submit --file <json>`, 형식 `tools/exp_queue/README.md`). 예상 메모리 3GB, 2코어, timeout_h 3. `selftest`와 `all`을 하나의 cmd로 이어도 된다. 큐 반영을 PROTOCOL대로 직접 확인한다(cpu_queue.md 줄, ps, 로그 크기, 끝나면 산출물 시각·끝 표시·Traceback 없음). 기다릴 때는 백그라운드 명령을 쓴다(orca 메일 폴링 금지). 짧은 점검 실행(수 초~1분, < 1GB)은 직접 돌려도 된다.
7. R 점검이 하나라도 어긋나면 멈추고 S2에 `send --type escalation`으로 알린다(로그 줄 그대로).
8. **코드는 결과 계산 전에 커밋한다**(커밋 해시를 result.md에 적음).
9. `result.md`: 로그 숫자를 그대로 옮긴다. 순서: 요약 → P0 → G2 test 경로(C2·C3·C4, 시나리오별 표, 켜진 지문 비율) → H29와 합친 판 → 진단 군(HARD·SOFT_ALL·V1·SEL_nc·SEL_d1·SEL_d2·SEL_or) → 5.2·5.3 → 선택 표 → 셀 점검 → R 점검 → 디스크. 판정은 쓰지 않는다(S2가 한다). 디스크 규칙(12-03): 이 가설의 삭제 후보 파일과 크기를 적는다(직접 지우지 않음).
10. 자기 파일만 커밋·푸시한다(`git add <경로>` 뒤 `git commit -m ... -- <경로>`, 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`, 푸시 전 `git pull --ff-only --rebase=false`, 실패하면 `git pull --rebase` 후 다시). `out/`은 커밋하지 않는다. design.md·spec_S3.md는 S2 파일이니 고치지 않는다. EXPERIMENTS.md도 S2가 쓴다.
11. 끝나면 `worker_done`(--outcome succeeded; 코드·환경 실패로 숫자를 못 내면 failed). 본문: P0 결과(P6 Δ̄, W0.3 시나리오별 Δ), 고른 (k_big, τ)_f와 full, C2 Δ̄·P, P7 최솟값, 판정 전체 17 최솟값(어느 시나리오인지), W0.3 최솟값, HARD·SOFT_ALL 비교, H29+SEL − H29 값, result.md 경로와 코드 커밋 해시.

## 규칙
- 하위 에이전트(Agent 도구)는 쓰지 않는다. 다른 가설 세션 파일(H24·H29 포함)은 건드리지 않는다. 질문은 `ask`, 막히면 `send --type escalation`.
- 실행 큐 규칙: CPU·Kaggle 커널·1GB 넘는 작업은 expq. Colab은 S4(`ctx_ea59e09f0ee3`) + `out/orchestration/requests.md` 기록 — 이 실험은 Colab을 쓰지 않는다.
- GPU·Kaggle 제출 없음.
