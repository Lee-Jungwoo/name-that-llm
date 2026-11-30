# S3 "v12 실험 H11" 스펙: 문체 잔차 모델로 하는 V40A 형제 잔차 (회사 질량 보존)

너는 S3 "v12 실험 H11" 세션이다. 상위는 S2 "실험 설계 v12-H11"(dispatch ctx_c08a7a4ef3c2)이다. 너의 dispatch id는 Orca가 준 preamble에 있다.

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지. 그대로 따른다. 특히 'expq 요청', 'S3의 큐 반영 확인', '저장소 규칙'.
2. `out/orchestration/spec_v12.md` (v12 규칙. 기준은 v11: 게이트 뒤 OOF BA 0.6420 로컬, 게이트 + Sinkhorn 0.6446).
3. `/home/ubuntu/.orca/cli/bin/orca skills get orchestration`.
4. **설계: `analysis_v12/H11_sib_resid/design.md`** — 이것대로 구현한다. 잔차 모델, 적용 식, α 고르는 절차, 순서, 군, 재현 점검, 판정 기준이 모두 여기 있다. 판정 기준과 고정값(C 1.0, α 격자 (0, 0.25, 0.5, 1, 2), nested 절차·동점 규칙, 적용 순서)은 고치지 않는다. 판정은 S2가 한다.
5. 참고 구현(같은 틀, 가장 가까움): `analysis_v12/H7_trio_stylo/h7lib.py`, `h7_eval.py`, `sim_h7.py`, `run_h7.sh`, `result.md`. `analysis_v12/H1_blend_w/h1lib.py`(Blend, gate, spec, sinkhorn_balance). v6 V40A 원래 식: `analysis_v6/inject.py` 78~95행 `apply`. `tools/exp_queue/README.md`(expq 요청 형식).

## 할 일
1. `analysis_v12/H11_sib_resid/h11lib.py` (공통)
   - h1lib(`load_base`, `load_deb`, `Blend`, `sinkhorn_balance`, `FAMILIES`, `W_BASE`)와 h7lib(`load_features_module`, `stylo_from_features`, `notebook_stylo_raw`, `load_train_text`)를 import한다(sys.path에 두 폴더를 넣는다). 두 파일은 고치지 않는다.
   - `stylo_resid(S, y, folds, pid)`: 설계 3.2. 회사 F마다 fold 밖 정답 F 행으로 `StandardScaler` → `LogisticRegression(C=1.0, max_iter=3000)` → fold k 모든 행 `predict_log_proba`. 반환 {F: s_F}. 누수 점검(R5)용 교집합도 반환.
   - `center(s)`, `apply_v40a(G, r_by_F, alpha_by_F)`: 설계 3.3 식(모든 행, 회사 logsumexp 되돌림, 다른 열 그대로).
   - `pick_alpha(G, r_by_F, y, folds, grid)`: 설계 3.4. 625개 조합마다 Sinkhorn(전체 행) argmax → fold k마다 나머지 4개 fold BA 최대 조합(동점: α 합 작은 것, 그다음 (gpt, gemini, claude, glm) 사전식) → R_nested, fold별 고른 α, full α(5개 fold 전체로 고른 조합)를 반환.
2. `analysis_v12/H11_sib_resid/h11_eval.py` (설계 4~6·8장, R1·R1b·R3·R5~R8)
   - 군: H4에서 BASE, RES_S, RES_L(r = `Blend.spec[F]` 중심화), 참고 표(full α, 고정 α 0.5, 회사 × α SK 표). C0·v10에서 BASE, RES_S(블렌드·게이트·α를 그 DeBERTa로 다시).
   - BOOT 생성 순서와 bootstrap·fold 부호는 h7_eval.py 것을 옮겨 쓴다. `PAIRS`·`pair_stats`는 `analysis_v12/pair_table/pair_v10_v11.py`에서 옮겨 쓴다(import하지 않음). 목표 쌍 5개: (gpt-5.6-luna, gpt-5.6-sol), (gpt-5.6-sol, gpt-5.6-terra), (gemini-3.7-flash, gemini-3.8-flash), (gemini-3.6-flash, gemini-3.7-flash), (glm-5.3, glm-5.3-flash).
   - R8: `analysis_v6/inject.py`의 `apply`(mode "v40a" 갈래)를 함수만 옮겨 와 난수 입력 100개로 `apply_v40a`와 비교(≤ 1e-12). inject.py는 import하면 맨 위에서 돌므로 import하지 않는다.
   - 출력: R1·R1b·R3·R5~R8(맞음/틀림), 군별 M2·SK와 fold별 BA, Δ(점 추정 [95% 구간] P(Δ>0)), fold별 Δ와 양수 fold 수, 설계 8장의 표 전부.
   - 저장: `out/v12/H11/resid_oof.npz`(ids, y, 회사별 s_F(문체), DeBERTa·군별 fold별 α와 full α, R_nested).
   - 마지막에 "== 판정 입력" 절: 설계 7장 C1, C2, C5, G1, G2의 값과 기준 대비 참/거짓을 한 줄씩. 끝 표시 `### H11 평가 끝`, 실패 시 `### H11 평가 실패`(예외를 잡아 Traceback 출력 뒤). 재현 점검(R6 제외)이 어긋나면 실패 표시 후 종료 코드 2.
   - `--selftest` 옵션: 격자 (0,)으로 모든 Δ가 정확히 0인지 확인(설계 6장 끝). `--quick`: bootstrap 100회.
3. `analysis_v12/H11_sib_resid/sim_h11.py` (설계 5장 G2 test 경로, R4)
   - `analysis_v12/H7_trio_stylo/sim_h7.py`(없으면 `analysis_v12/H3_gbdt_meta/sim_h3.py`)를 복사해 군만 BASE · RES_S · RES_L로 바꾼다. G와 RES_L spec은 `Blend(..., lsm_fn=_lsm)`(bh)에서, nested α도 bh의 G로 `pick_alpha`를 다시 돌려 R_nested를 만든다. RES_S의 문체 s_F는 h11_eval과 같은 함수로 만든다. H1 `common.py`·`h1lib.py`는 import만, H6 `gamma_cell.py`는 읽어서 exec만 한다.
   - R6(H3과 같은 게이트 재현)·R4(BASE = `out/v12/H3/sim_runs.csv` BASE 줄, ≤ 1e-9)를 먼저 확인하고 어긋나면 멈춘다.
   - 출력: bh에서 고른 α, 시나리오별 평균 BA, 평균 Δ(RES_S − BASE, RES_L − BASE) [반복 최소, 최대], Δ>0 반복 비율, 바뀐 지문(고침/망침), P 6개 Δ̄, P 7개 최솟값, H·S(참고), Δ̄ bootstrap 구간(참고), m18의 목표 쌍 5개 상호 오답. "== 판정 입력" 절에 C3·C4 값과 참/거짓. 반복별 값 `out/v12/H11/sim_runs.csv`. 끝 표시 `### H11 시뮬레이션 끝` / `### H11 시뮬레이션 실패`.
   - `--selftest`(격자 (0,)) 옵션: d·chg 열이 모두 0인지.
4. `analysis_v12/H11_sib_resid/run_h11.sh`: run_h7.sh와 같은 틀. `set -euo pipefail`, `OMP_NUM_THREADS=2`, `.venv/bin/python -I -W ignore`로 h11_eval.py → sim_h11.py를 차례로 실행하고 각 로그(`logs/h11_eval.log`, `logs/sim_h11.log`)에 쓴다. expq 판정용 로그 `logs/run_h11.log`에는 마지막에 `### H11 run 끝` 또는 `### H11 run 실패`.
5. 먼저 로컬에서 selftest와 작은 점검만 한다(`--selftest`, `--quick`, 시나리오 m6 R 2 — 1GB·1~2분 이하. 출력은 `out/v12/H11/selftest/`, `out/v12/H11/quick/`). 본 실행은 **expq**에 한 작업으로 낸다: kind `cpu`, `requester_name` "v12 실험 H11", **`requester_dispatch`는 너 자신의 dispatch id**, `est_mem_gb` 1.5, `est_cores` 2, `timeout_h` 1, `outputs`(세 로그, `out/v12/H11/resid_oof.npz`, `out/v12/H11/sim_runs.csv`), `done_marker` `### H11 run 끝`, `fail_marker` `### H11 run 실패`. 로컬 점검이 1GB나 2분을 넘을 것 같으면 그것도 expq로 낸다.
6. PROTOCOL 'S3의 큐 반영 확인'대로 직접 확인한다: submit 종료 코드와 작업 id → 1분 안에 `out/orchestration/cpu_queue.md` 줄(요청자 id, 명령, 종류) → running이면 `ps -p <PID> -o pid,etime,rss,cmd`와 로그 증가 → done이면 산출물 시각, 끝 표시, Traceback 없음. 기다릴 때는 백그라운드 until 루프를 쓰고 orca 메일 폴링은 하지 않는다.
7. `analysis_v12/H11_sib_resid/result.md`: 실행 정보(작업 id, 시간, 메모리, 확인 내용), 재현 점검 표, 군별 표, Δ 표, 설계 8장 표, test 경로 표, 판정 입력 표(설계 7장 각 조건의 값과 참/거짓). 숫자는 로그에서 그대로 옮긴다. 결론은 쓰지 말고 "판정은 S2"라고 적는다. 추측에는 "(추정)".
8. 커밋: 자기 파일만(`analysis_v12/H11_sib_resid/` 아래 네가 만든 코드·로그·result.md). `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, 푸시 전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase`). 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. design.md·spec_S3.md는 S2 파일이니 건드리지 않는다. `out/`은 커밋하지 않는다.
9. S2에 `worker_done`으로 보고한다(본문: 무엇을 했는지, 판정 입력 숫자 요약, result.md 경로). 실행이 끝났으면 `--outcome succeeded`.

## 채택 뒤 추가 일 (S2가 send로 지시할 때만)
- 설계 9장: `make_v12_H11.py`로 `name_that_llm_v12_H11.ipynb`와 `analysis_v12/H11_sib_resid/kernel/`(`kernel-metadata.json` id `blkbeansoymilk/name-that-llm-v12-h11`, `"is_private": true`, 나머지는 `analysis_v11/v11_final/kernel/kernel-metadata.json`과 같게; 노트북 사본은 바이트까지 같게)를 만든다. v11과의 diff, JSON 유효성, 잔차 셀 로컬 점검(±0.0005)을 로그로 남긴다.
- **커널 push·실행·Kaggle 제출은 하지 않는다.** S1이 정한다.

## 규칙
- 파일 위치: `analysis_v12/H11_sib_resid/`, 산출물 `out/v12/H11/`, 노트북이면 `name_that_llm_v12_H11.ipynb`.
- 패키지: 공유 `.venv`의 scikit-learn만 쓴다. 공유 `.venv`에 설치하지 않는다.
- 실행 큐: CPU·Kaggle 커널·1GB 넘는 작업은 expq(PROTOCOL 'expq 요청'). Colab GPU는 이 실험에 필요 없다(쓰게 되면 S4 `ctx_ea59e09f0ee3` + `out/orchestration/requests.md` 기록, 그 전에 S2에 ask).
- 요청 본문(expq는 `requester_dispatch`)에는 반드시 너 자신의 dispatch id를 넣는다.
- 다른 가설 세션의 파일은 고치지 않는다(import·복사만). 기존 파일 삭제·통째 덮어쓰기는 하지 않는다(필요하면 S2에 ask).
- 하위 에이전트(Agent 도구)·helper worker는 쓰지 않는다.
- 재현 점검이 어긋나거나 막히면 S2에 `send --type escalation`, 질문은 `ask`. 숫자에는 그 양의 이름을 붙이고, 추측에는 "(추정)".
