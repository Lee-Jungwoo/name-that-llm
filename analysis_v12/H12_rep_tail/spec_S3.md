# S3 "v12 실험 H12" 스펙: flash와 원본의 반복·꼬리 차이 피처 LR 분기를 v11 블렌드에 섞기

너는 S3 "v12 실험 H12"이다. 상위는 S2 "실험 설계 v12-H12"(dispatch **ctx_0ed998b46bd9**)이다. 네 dispatch id는 시작 안내(preamble)에 있다. 모든 요청 본문(expq는 `requester_dispatch`)에 **네 dispatch id**를 넣어라.

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지. 그대로 따른다. 특히 "expq 요청", "**S3의 큐 반영 확인**", "저장소 규칙", "보고 규칙". 단, 기준 수치는 v10이 아니라 **v11**이다(게이트 뒤 OOF BA 0.6420 로컬, 게이트 + Sinkhorn 0.6446).
2. `out/orchestration/spec_v12.md` (v12 규칙).
3. `/home/ubuntu/.orca/cli/bin/orca skills get orchestration`.
4. **설계: `analysis_v12/H12_rep_tail/design.md`** — 이것대로 구현한다. 피처 21개 정의(3.2·3.3), 문체 27개(3.4), LR·섞기(3.5), T0 잘림 규칙(4.1), 군(4.2), 지표(5장), 재현 점검(5.3), 판정 기준(7장)이 모두 여기 있다. 고정값(피처 목록·정의, C 1.0, w 0.1, T0 문턱)과 판정 기준은 고치지 않는다. 판정은 S2가 한다. 설계와 다르게 해야 할 이유가 생기면 바꾸기 전에 S2에 ask.
5. 참고 구현(같은 틀, **복사해서 피처만 바꾼다**, import 금지):
   - `analysis_v12/H10_tok_eff/` (`h10lib.py`, `h10_eval.py`, `sim_h10.py`, `run_h10.sh`, `unit_tok.py`, `result.md`): 새 피처 LR 분기를 블렌드에 w로 섞는 바로 앞 실험. P0 쌍 LR AUC, 길이 잔차 군, LEN, 가드(C0·v10), BOOT, selftest, "== 판정 입력" 절이 모두 있다. 군 이름 TKS/TKR/STK를 RTS/RTR/STR로 바꾸고, 피처 입력을 `rt_feats.npz`로 바꾼다.
   - `analysis_v12/H7_trio_stylo/h7lib.py`: 문체 27개(`load_features_module`, `stylo_from_features`, `notebook_stylo_raw`). import해도 된다.
   - `analysis_v12/H1_blend_w/h1lib.py` (import만), `analysis_v12/pair_table/pair_v10_v11.py`(`PAIRS`, `pair_stats` 옮겨 씀, import 금지).
   - `analysis_intra_org/features.py`의 `WORD_RE`, `SENT_RE`, `FUNC`(h12feat.py에 문자열 상수로 복사).
   - `tools/exp_queue/README.md`(expq 요청 형식).

## 1단계: 코드와 CPU 점검
1. `analysis_v12/H12_rep_tail/h12feat.py`: `rt_feats(texts) -> (X n×21 float64, names, logwc, lognc)`(설계 3.2·3.3, 이름·순서 고정). 표준 라이브러리(`re`, `zlib`, `math`) + numpy만 쓴다(노트북이 그대로 복사함). 외부 파일·인터넷 없음.
2. `analysis_v12/H12_rep_tail/unit_feat.py`: 설계 R3. 손으로 만든 지문 4개(반복 구절, `?`로 끝남, `”`로 끝남, 문장 부호 없이 끝남, 축약형 `don’t`, 문장 1개짜리)를 **따로 짠 계산**(rt_feats를 부르지 않는 별도 반복문 구현)과 21개 비교 ≤ 1e-12. 지문 하나는 손으로 셈한 기대값(예: rep2, end_q, end_open, last_conn)도 몇 개 적어 맞는지 본다. 로그 `logs/unit_feat.log`. 가벼우니 로컬에서 돌려도 된다.
3. `analysis_v12/H12_rep_tail/feat_train.py` (.venv): train text를 oof_v10 ids 순서로 맞춰 `rt_feats` → `out/v12/H12/rt_feats.npz`(설계 3.3 키). **T0 표**(설계 4.1: 라벨별·전체 end_open 비율, 공개 test 3행 값, 라벨별 끝 문자 분포)와 T0 규칙 결과(RT 21개 / RT12)를 로그에 쓴다. R7(정렬, 유한값, 두 번 계산해 같음). 끝 표시 `### H12 피처 끝` / 실패 `### H12 피처 실패`.
4. `analysis_v12/H12_rep_tail/h12lib.py`: `h10lib.py`를 복사해 피처 로딩만 바꾼다(lr_oof, to_M, resid_fit/apply(잔차 변수 logwc + lognc), pair_lr_auc, pair_dz).
5. `analysis_v12/H12_rep_tail/h12_eval.py` (.venv): `h10_eval.py`를 복사해 설계 5.1(P0: LEN, STY, RT, STY+RT, LEN+RT, RTR, STY+REP, STY+POS, STY+END 입력과 d_P, 목표 3쌍 라벨별 피처 평균·dz, 길이·문체 상관)·5.2(군 BASE, RTS, RTR, STY, STR, LEN, RT12, 묶음 REP/POS/END, w 표, C 표)·6장 표, R1·R1b·R5·R6·R7·R8. T0 규칙이 RT12를 고르면(feat_train.log) RT를 RT12로 바꿔 쓰고 그 사실을 로그 첫머리에 적는다. 출력 끝 "== 판정 입력" 절: 설계 7장 P0, C1, C4, C5, C6, G1, G2의 값과 기준 대비 참/거짓을 한 줄씩. 저장 `out/v12/H12/rt_oof.npz`. 끝 표시 `### H12 평가 끝`, 실패 `### H12 평가 실패`. 재현 점검(R5 제외)이 어긋나면 실패 표시 후 종료 코드 2. `--selftest`(가짜 21열, w = 0 → 모든 Δ 정확히 0), `--quick`(bootstrap 100회).
6. `analysis_v12/H12_rep_tail/sim_h12.py`: `sim_h10.py`를 복사해 군만 BASE · RTS · RTR로(M은 `out/v12/H12/rt_oof.npz`, w 0.1). R4(기준 `out/v12/H10/sim_runs.csv` BASE 줄)를 먼저 확인. "== 판정 입력" 절에 C2·C3 값과 참/거짓. 반복별 값 `out/v12/H12/sim_runs.csv`. 끝 표시 `### H12 시뮬레이션 끝` / `### H12 시뮬레이션 실패`. `--selftest`(w = 0).
7. `analysis_v12/H12_rep_tail/run_h12.sh`: run_h10.sh 틀. `set -euo pipefail`, `OMP_NUM_THREADS=2`, `.venv/bin/python -I -W ignore`로 (본 평가일 때만) feat_train.py → h12_eval.py → sim_h12.py, 각 로그에 쓰고, `logs/run_h12.log` 마지막에 `### H12 run 끝` / `### H12 run 실패`. 인자 `selftest`면 feat_train 없이 두 스크립트를 `--selftest`로(출력 `out/v12/H12/selftest/`).

## 2단계: 실행 (모두 expq, GPU·인터넷 없음)
1. selftest: `run_h12.sh selftest`를 expq `cpu`(est_mem_gb 1.5, est_cores 2, timeout_h 1, log `analysis_v12/H12_rep_tail/logs/run_h12_selftest.log`).
2. 본 평가: expq `cpu`, `requester_name` "v12 실험 H12", `requester_dispatch` = 네 dispatch id, cmd `bash analysis_v12/H12_rep_tail/run_h12.sh`, `log` `analysis_v12/H12_rep_tail/logs/run_h12.log`, `est_mem_gb` 1.5, `est_cores` 2, `timeout_h` 1, `outputs`(로그들, `out/v12/H12/rt_feats.npz`, `out/v12/H12/rt_oof.npz`, `out/v12/H12/sim_runs.csv`), `done_marker` `### H12 run 끝`, `fail_marker` `### H12 run 실패`.
3. 각 작업마다 PROTOCOL 'S3의 큐 반영 확인: expq'를 그대로 한다(submit 종료 코드와 작업 id, 1분 안에 `cpu_queue.md` 줄, running이면 `ps`·로그 크기, done 뒤 산출물 시각·끝 표시·Traceback 없음). 기다릴 때는 백그라운드 명령을 쓰고 orca 메일 폴링은 하지 않는다.
4. P0가 거짓이어도 h12_eval·sim_h12는 끝까지 돌리고 그대로 보고한다(판정은 S2).

## 3단계: 보고
1. `analysis_v12/H12_rep_tail/result.md`: 실행 정보(expq 작업 id·시간·메모리, 확인 내용), 재현 점검 표, **T0 표**, P0 표(입력 × 8쌍, d_P), 목표 3쌍 피처 평균·dz 표, 길이·문체 상관 표, 군별 표, Δ 표(STR − STY 포함), 설계 6장 표, test 경로 표, 판정 입력 표(설계 7장 각 조건의 값과 참/거짓). 숫자는 로그에서 그대로 옮긴다. 결론은 쓰지 말고 "판정은 S2"라고 적는다. 추측에는 "(추정)".
2. 커밋: 자기 파일만(`analysis_v12/H12_rep_tail/` 아래 네가 만든 코드·로그·result.md). `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, 푸시 전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase`). 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. design.md·spec_S3.md는 S2 파일이니 건드리지 않는다. `out/`은 커밋하지 않는다.
3. S2에 `worker_done`으로 보고한다(본문: 무엇을 했는지, T0·P0·판정 입력 숫자 요약, result.md 경로). 실행이 끝났으면 `--outcome succeeded`.

## 채택 뒤 추가 일 (S2가 send로 지시할 때만)
- 설계 8장: `make_v12_H12.py`로 `name_that_llm_v12_H12.ipynb`(test 잘림 대체 규칙 포함), `analysis_v12/H12_rep_tail/kernel/`(`kernel-metadata.json` id `blkbeansoymilk/name-that-llm-v12-h12`, `"is_private": true`, 나머지는 `analysis_v11/v11_final/kernel/kernel-metadata.json`과 같게; 노트북 사본은 바이트까지 같게)를 만든다. v11과의 diff, JSON 유효성, 로컬 점검(X ≤ 1e-9, M2·SK ±0.0005, 공개 test 3행)을 로그로 남긴다.
- **커널 push·실행, Kaggle 제출은 하지 않는다.** S1이 정한다.

## 규칙
- 파일 위치: `analysis_v12/H12_rep_tail/`, 산출물 `out/v12/H12/`, 노트북이면 `name_that_llm_v12_H12.ipynb`.
- 패키지: 공유 `.venv`만 쓴다. 설치하지 않는다.
- 실행 큐: CPU·Kaggle 커널·1GB 넘는 작업은 expq(PROTOCOL 'expq 요청'). 이 실험은 Colab·GPU를 쓰지 않는다(Colab이 필요해지면 S2에 먼저 ask; Colab은 **S4 `ctx_ea59e09f0ee3`** + `out/orchestration/requests.md` 기록).
- 요청 본문(expq는 `requester_dispatch`)에는 반드시 너 자신의 dispatch id를 넣는다.
- 다른 가설 세션의 파일은 고치지 않는다(import·복사만). 기존 파일 삭제·통째 덮어쓰기는 하지 않는다(필요하면 S2에 ask).
- 하위 에이전트(Agent 도구)·helper worker는 쓰지 않는다.
- 재현 점검이 어긋나거나 막히면 S2에 `send --type escalation`, 질문은 `ask`. 숫자에는 그 양의 이름을 붙이고, 추측에는 "(추정)".
