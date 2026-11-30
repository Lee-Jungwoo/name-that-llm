# S3 "v12 실험 H1" 스펙: v11 분기에 맞춘 블렌드 가중치 (lora 0.4 / deb 0.3 / ng 0.3)

너는 S3 "v12 실험 H1" 세션이다. 상위는 S2 "실험 설계 v12-H1"(dispatch ctx_09f58c19e727)이다. 너의 dispatch id는 Orca가 준 preamble에 있다.

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지. 그대로 따른다. 특히 'expq 요청', 'S3의 큐 반영 확인', '저장소 규칙'.
2. `out/orchestration/spec_v12.md` (v12 규칙. 기준은 v11).
3. `/home/ubuntu/.orca/cli/bin/orca skills get orchestration`.
4. **설계: `analysis_v12/H1_blend_w/design.md`** — 이것대로 구현한다. 군, 계산, 재현 점검, 판정 기준이 모두 여기 있다. 판정 기준은 고치지 않는다. 판정은 S2가 한다.
5. `tools/exp_queue/README.md` (expq 요청 형식).

## 할 일
1. `analysis_v12/H1_blend_w/h1_eval.py` (설계 4.1, 4.3 R1~R4·R7)
   - `analysis_v11/H4_deb_stage1_ep2/h4_eval.py`의 함수(lsm, best_t, sinkhorn_balance, gate, nested, paired bootstrap)를 옮겨 쓰고, 블렌드 가중치를 인자로 받게 한다. h4_eval.py는 고치지도 import하지도 않는다(import하면 실행됨).
   - DeBERTa 세 가지(H4 판정, C0·v10 가드)에서 BASE(0.6/0.2/0.2), A1(0.4/0.3/0.3), A2(nested)를 계산한다.
   - 출력: 재현 점검 R1~R4(맞음/틀림), 군별 M1 블렌드·게이트 뒤·게이트 + Sinkhorn과 fold별 BA, Δ(점 추정 [95% 구간] P(Δ>0), bootstrap 1,000회 seed 0, h4_eval.py와 같은 BOOT 생성 순서), fold별 Δ와 양수 fold 수, 이웃 9칸 표와 평균, 66개 조합 게이트 뒤 표(상위 10개, 전체는 `out/v12/H1/grid_gate.csv`), 게이트 뒤 BA로 고르는 nested(참고), R7 커널 로짓 점검.
   - 마지막에 "== 판정 입력" 절: 설계 5장 C1, C2, C3, G1, G2, N의 값과 기준 대비 참/거짓을 한 줄씩. 끝 표시 `### H1 평가 끝`, 실패 시 `### H1 평가 실패`(예외를 잡아 Traceback 출력 뒤).
2. `analysis_v12/H1_blend_w/sim_h1.py` (설계 4.2, 4.3 R5·R6)
   - `analysis_v11/H6_gamma_nc/sim_h6.py`의 시나리오 코드와 난수 규칙을 옮겨 쓴다. H1 `analysis_v11/H1_assign/common.py`는 import만, H6 `gamma_cell.py`는 읽어서 exec만 한다(sim_h6.py와 같은 방식). 다른 가설 파일은 고치지 않는다.
   - 먼저 R6(옮겨 쓴 게이트로 만든 v10 G == `load_oof()`의 G), R5(v10 G로 G2·BASE를 돌려 `out/v11/H6/sim_runs.csv`의 G2·BASE 열과 (scen, seed)별 같음). 어긋나면 멈춘다.
   - 그다음 H4 DeBERTa로 BASE(0.6/0.2/0.2 + G2)와 A1(0.4/0.3/0.3 + G2). h1_eval에서 nested 선택이 A1과 다른 fold가 있으면 A2도 돌린다(두 스크립트가 같은 선택 함수를 쓰게 하거나, sim_h1이 직접 다시 계산).
   - 출력: 시나리오별 평균 BA(BASE, A1), 평균 Δ [반복 최소, 최대] Δ>0 반복 비율, P 6개 Δ̄, P 7개 최솟값, H·S 표(참고), Δ̄ bootstrap 2.5·97.5 백분위수(참고), "== 판정 입력" 절에 C4·C5 값과 참/거짓. 반복별 값 `out/v12/H1/sim_runs.csv`. 끝 표시 `### H1 시뮬레이션 끝` / `### H1 시뮬레이션 실패`.
3. `analysis_v12/H1_blend_w/run_h1.sh`: `set -e`, `OMP_NUM_THREADS=1`, `.venv/bin/python -I -W ignore`로 두 스크립트를 차례로 실행하고 각 로그(`logs/h1_eval.log`, `logs/sim_h1.log`)에 쓴다. expq 판정용 로그(`logs/run_h1.log`)에는 마지막에 `### H1 run 끝`(둘 다 성공) 또는 `### H1 run 실패`를 쓴다.
4. 실행은 **expq**에 한 작업으로 낸다: kind `cpu`, `requester_name` "v12 실험 H1", **`requester_dispatch`는 너 자신의 dispatch id**, `est_mem_gb` 1.5, `est_cores` 1, `timeout_h` 1, `outputs`(두 로그, `out/v12/H1/sim_runs.csv`, `out/v12/H1/grid_gate.csv`), `done_marker`·`fail_marker`. 먼저 로컬에서 빠른 점검(예: `--scen m6` 같은 작은 옵션, 1GB·몇 초 수준)으로 코드 경로만 확인해도 된다. 1GB 넘는 작업이나 본 실행은 반드시 expq로.
5. PROTOCOL 'S3의 큐 반영 확인'대로 직접 확인한다: submit 종료 코드와 작업 id → 1분 안에 `out/orchestration/cpu_queue.md` 줄(요청자 id, 명령, 종류) → running이면 `ps -p <PID> -o pid,etime,rss,cmd`와 로그 증가 → done이면 산출물 시각, 끝 표시, Traceback 없음. 기다릴 때는 백그라운드 until 루프를 쓰고 orca 메일 폴링은 하지 않는다.
6. `analysis_v12/H1_blend_w/result.md`: 실행 정보(작업 id, 시간, 메모리), 재현 점검 표, 군별 표, Δ 표, test 경로 표, 판정 입력 표(설계 5장 각 조건의 값과 참/거짓), 해석 메모(추측에는 "(추정)"). 숫자는 로그에서 그대로 옮긴다. 결론은 쓰지 말고 "판정은 S2"라고 적는다.
7. 커밋: 자기 파일만(`analysis_v12/H1_blend_w/` 아래 네가 만든 코드·로그·result.md). `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, 푸시 전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase`). 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. design.md·spec_S3.md는 S2 파일이니 건드리지 않는다. `out/`은 커밋하지 않는다.
8. S2에 `worker_done`으로 보고한다(본문: 무엇을 했는지, 판정 입력 숫자 요약, result.md 경로). 실행이 끝났으면 `--outcome succeeded`.

## 채택 뒤 추가 일 (S2가 send로 지시할 때만)
- 설계 6장: `make_v12_H1.py`로 `name_that_llm_v12_H1.ipynb`(v11 노트북에서 셀 8 `blend3` 한 줄과 셀 0 머리말만 바꿈)와 `analysis_v12/H1_blend_w/kernel/`(`kernel-metadata.json` id `blkbeansoymilk/name-that-llm-v12-h1`, `"is_private": true`, 나머지는 `analysis_v11/v11_final/kernel/kernel-metadata.json`과 같게; 노트북 사본은 바이트까지 같게)를 만든다. diff 출력과 JSON 유효성 확인을 로그로 남긴다.
- **커널 push·실행·Kaggle 제출은 하지 않는다.** S1이 정한다.

## 규칙
- 파일 위치: `analysis_v12/H1_blend_w/`, 산출물 `out/v12/H1/`, 노트북이면 `name_that_llm_v12_H1.ipynb`.
- 실행 큐: CPU·Kaggle 커널·1GB 넘는 작업은 expq. Colab GPU는 이 실험에 필요 없다(쓰게 되면 S4 `ctx_ea59e09f0ee3` + `out/orchestration/requests.md` 기록, 그 전에 S2에 ask).
- 다른 가설 세션의 파일은 고치지 않는다(import·복사만). 기존 파일 삭제·통째 덮어쓰기는 하지 않는다(필요하면 S2에 ask).
- 하위 에이전트(Agent 도구)·helper worker는 쓰지 않는다.
- 재현 점검이 어긋나거나 막히면 S2에 `send --type escalation`, 질문은 `ask`. 숫자에는 그 양의 이름을 붙이고, 추측에는 "(추정)".
