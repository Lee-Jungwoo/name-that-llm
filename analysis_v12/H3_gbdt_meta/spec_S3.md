# S3 "v12 실험 H3" 스펙: 분기 로짓 + 문체 통계량 GBDT 메타 분류기를 v11 블렌드에 섞기

너는 S3 "v12 실험 H3" 세션이다. 상위는 S2 "실험 설계 v12-H3"(dispatch ctx_84c8993a88ea)이다. 너의 dispatch id는 Orca가 준 preamble에 있다.

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지. 그대로 따른다. 특히 'expq 요청', 'S3의 큐 반영 확인', '저장소 규칙'.
2. `out/orchestration/spec_v12.md` (v12 규칙. 기준은 v11).
3. `/home/ubuntu/.orca/cli/bin/orca skills get orchestration`.
4. **설계: `analysis_v12/H3_gbdt_meta/design.md`** — 이것대로 구현한다. 입력, 메타 절차, 군, 재현 점검, 판정 기준이 모두 여기 있다. 판정 기준과 하이퍼파라미터는 고치지 않는다. 판정은 S2가 한다.
5. 참고 구현: `analysis_v12/H1_blend_w/h1lib.py`, `h1_eval.py`, `sim_h1.py`, `result.md`(12-H1, 같은 틀). `tools/exp_queue/README.md`(expq 요청 형식).

## 할 일
1. `analysis_v12/H3_gbdt_meta/h3_eval.py` (설계 3장, 4장, 5.1, 5.3 R1~R4·R7)
   - `analysis_v12/H1_blend_w/h1lib.py`를 import해서 `load_base`, `load_deb`, `Blend`(lsm, best_t, gate, sinkhorn_balance)를 쓴다. h1lib는 고치지 않는다. bootstrap(BOOT 생성 순서)은 h1_eval.py에서 옮겨 쓴다.
   - 문체 통계량 27개(설계 3.1)와 R3 점검. text는 `data/train.csv`를 v10 OOF `ids` 순서로.
   - 메타 절차(설계 3.2): 바깥 5-fold × (안쪽 4번 + 바깥 1번), `staged_predict_proba`로 반복 수 25~400 중 안쪽 log loss 최소 선택, T_meta. 하이퍼파라미터는 설계 값 그대로. R4(결정성), R7(prompt 누수 0).
   - 군(설계 4장): H4에서 BASE, META, M-only, META-nost, META-fix200, w 표·nested w. C0·v10에서 BASE, META(메타 다시 학습).
   - 출력: 재현 점검 R1~R4·R7(맞음/틀림), 군별 M1 블렌드·게이트 뒤·게이트 + Sinkhorn과 fold별 BA, Δ(점 추정 [95% 구간] P(Δ>0), bootstrap 1,000회 seed 0), fold별 Δ와 양수 fold 수, 설계 5.1의 지문 단위 표(블렌드 오답·메타 정답 수 등), fold별 n_k·T_meta·메타 OOF NLL.
   - 메타 출력 저장: `out/v12/H3/meta_oof.npz`(ids, `M_H4`, `M_C0`, `M_v10`, 참고 군의 M, 각 T_meta와 n_k). sim_h3.py가 `M_H4`를 불러 쓴다.
   - 마지막에 "== 판정 입력" 절: 설계 6장 C1, G1, G2의 값과 기준 대비 참/거짓을 한 줄씩. 끝 표시 `### H3 평가 끝`, 실패 시 `### H3 평가 실패`(예외를 잡아 Traceback 출력 뒤). 재현 점검이 어긋나면 실패 표시 후 종료 코드 2.
2. `analysis_v12/H3_gbdt_meta/sim_h3.py` (설계 5.2, 5.3 R5·R6)
   - `analysis_v12/H1_blend_w/sim_h1.py`를 옮겨 쓰고 군만 BASE·META로 바꾼다(`G_META = bh.gate(0.8 · bh.blend(W_BASE) + 0.2 · M_H4)`, `bh`는 `lsm_fn=_lsm`). H1 `common.py`·`h1lib.py`는 import만, H6 `gamma_cell.py`는 읽어서 exec만 한다. 다른 가설 파일은 고치지 않는다.
   - R6, R5를 먼저 확인하고 어긋나면 멈춘다.
   - 출력: 시나리오별 평균 BA(BASE, META), 평균 Δ [반복 최소, 최대] Δ>0 반복 비율과 바뀐 지문(고침/망침), P 6개 Δ̄, P 7개 최솟값, H·S(참고), Δ̄ bootstrap 2.5·97.5 백분위수(참고), "== 판정 입력" 절에 C2·C3 값과 참/거짓. 반복별 값 `out/v12/H3/sim_runs.csv`. 끝 표시 `### H3 시뮬레이션 끝` / `### H3 시뮬레이션 실패`.
3. `analysis_v12/H3_gbdt_meta/run_h3.sh`: `set -e`, `OMP_NUM_THREADS=2`, `.venv/bin/python -I -W ignore`로 h3_eval.py → sim_h3.py를 차례로 실행하고 각 로그(`logs/h3_eval.log`, `logs/sim_h3.log`)에 쓴다. expq 판정용 로그 `logs/run_h3.log`에는 마지막에 `### H3 run 끝`(둘 다 성공) 또는 `### H3 run 실패`를 쓴다.
4. 먼저 로컬에서 아주 작은 점검만 한다(예: `--quick` 옵션으로 max_iter 50, 바깥 fold 1개, 시나리오 m6 R 2 — 1GB·1~2분 이하). 본 실행은 **expq**에 한 작업으로 낸다: kind `cpu`, `requester_name` "v12 실험 H3", **`requester_dispatch`는 너 자신의 dispatch id**, `est_mem_gb` 1.5, `est_cores` 2, `timeout_h` 2, `outputs`(세 로그, `out/v12/H3/meta_oof.npz`, `out/v12/H3/sim_runs.csv`), `done_marker` `### H3 run 끝`, `fail_marker` `### H3 run 실패`.
5. PROTOCOL 'S3의 큐 반영 확인'대로 직접 확인한다: submit 종료 코드와 작업 id → 1분 안에 `out/orchestration/cpu_queue.md` 줄(요청자 id, 명령, 종류) → running이면 `ps -p <PID> -o pid,etime,rss,cmd`와 로그 증가 → done이면 산출물 시각, 끝 표시, Traceback 없음. 기다릴 때는 백그라운드 until 루프를 쓰고 orca 메일 폴링은 하지 않는다.
6. `analysis_v12/H3_gbdt_meta/result.md`: 실행 정보(작업 id, 시간, 메모리), 재현 점검 표, 군별 표, Δ 표, 지문 단위 표, test 경로 표, 판정 입력 표(설계 6장 각 조건의 값과 참/거짓), 해석 메모(추측에는 "(추정)"). 숫자는 로그에서 그대로 옮긴다. 결론은 쓰지 말고 "판정은 S2"라고 적는다.
7. 커밋: 자기 파일만(`analysis_v12/H3_gbdt_meta/` 아래 네가 만든 코드·로그·result.md). `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, 푸시 전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase`). 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. design.md·spec_S3.md는 S2 파일이니 건드리지 않는다. `out/`은 커밋하지 않는다.
8. S2에 `worker_done`으로 보고한다(본문: 무엇을 했는지, 판정 입력 숫자 요약, result.md 경로). 실행이 끝났으면 `--outcome succeeded`.

## 채택 뒤 추가 일 (S2가 send로 지시할 때만)
- 설계 7장: `make_v12_H3.py`로 `name_that_llm_v12_H3.ipynb`와 `analysis_v12/H3_gbdt_meta/kernel/`(`kernel-metadata.json` id `blkbeansoymilk/name-that-llm-v12-h3`, `"is_private": true`, 나머지는 `analysis_v11/v11_final/kernel/kernel-metadata.json`과 같게; 노트북 사본은 바이트까지 같게)를 만든다. v11과의 diff, JSON 유효성, 메타 셀 로컬 점검(설계 7장)을 로그로 남긴다.
- **커널 push·실행·Kaggle 제출은 하지 않는다.** S1이 정한다.

## 규칙
- 파일 위치: `analysis_v12/H3_gbdt_meta/`, 산출물 `out/v12/H3/`, 노트북이면 `name_that_llm_v12_H3.ipynb`.
- 패키지: 공유 `.venv`의 scikit-learn `HistGradientBoostingClassifier`를 쓴다. 공유 `.venv`에 설치하지 않는다(다른 패키지가 꼭 필요하면 `out/v12/H3/venv`에 따로 만들되 먼저 S2에 ask).
- 실행 큐: CPU·Kaggle 커널·1GB 넘는 작업은 expq. Colab GPU는 이 실험에 필요 없다(쓰게 되면 S4 `ctx_ea59e09f0ee3` + `out/orchestration/requests.md` 기록, 그 전에 S2에 ask).
- 다른 가설 세션의 파일은 고치지 않는다(import·복사만). 기존 파일 삭제·통째 덮어쓰기는 하지 않는다(필요하면 S2에 ask).
- 하위 에이전트(Agent 도구)·helper worker는 쓰지 않는다.
- 재현 점검이 어긋나거나 막히면 S2에 `send --type escalation`, 질문은 `ask`. 숫자에는 그 양의 이름을 붙이고, 추측에는 "(추정)".
