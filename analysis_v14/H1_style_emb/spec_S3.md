# S3 "v14 실험 H1" 스펙: 동결 문체 임베딩(StyleDistance) LR 분기를 v11 블렌드에 섞기

너는 S3 "v14 실험 H1"이다. 상위는 S2 "실험 설계 v14-H1"(dispatch **ctx_57f10c0414db**)이다. 네 dispatch id는 시작 안내(preamble)에 있다. 모든 요청 본문(expq는 `requester_dispatch`)에 **네 dispatch id**를 넣어라.

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지. 그대로 따른다. 특히 "expq 요청", "**S3의 큐 반영 확인**", "저장소 규칙", "보고 규칙". 단, 기준 수치는 v10이 아니라 **v11**이다(게이트 뒤 OOF BA 0.6420 로컬, 게이트 + Sinkhorn 0.6446, Public LB 0.610). 파일 위치는 v14 규칙대로 `analysis_v14/H1_style_emb/`, 산출물 `out/v14/H1/`, 실험 기록 이름은 "실험 14-H1"이다.
2. `out/orchestration/spec_v14.md` (v14 규칙).
3. `/home/ubuntu/.orca/cli/bin/orca skills get orchestration`.
4. **설계: `analysis_v14/H1_style_emb/design.md`** — 이것대로 구현한다. 모델·리비전(2장), 지문·풀 표본(3.1), 임베딩(3.2), LR·섞기(3.3), 군(4장), 지표와 P0(5장), 재현 점검(5.3), 판정 기준(7장)이 모두 여기 있다. 고정값(모델 리비전, 풀 라벨당 2,000 seed 0, train 가중치 12, L2 정규화, C 1.0, w 0.1, P0 문턱)과 판정 기준은 고치지 않는다. 판정은 S2가 한다. 설계와 다르게 해야 할 이유가 생기면 바꾸기 전에 S2에 ask.
5. 참고 구현(같은 틀, **복사해서 입력만 바꾼다**, import 금지):
   - `analysis_v12/H12_rep_tail/` (`h12lib.py`, `h12_eval.py`, `sim_h12.py`, `run_h12.sh`, `result.md`): 새 피처 LR 분기를 블렌드에 w로 섞는 바로 앞 실험. P0, 길이 잔차 군, 가드(C0·v10), BOOT, selftest, "== 판정 입력" 절이 모두 있다. 군 이름을 SES/SER/SET/STYP/STY로 바꾸고, 입력을 `se_emb.npz`로, LR 학습 행에 풀 표본(가중치 1)을 더하고 train 행 가중치를 12로 한다.
   - `analysis_v12/H1_blend_w/h1lib.py`, `analysis_v12/H7_trio_stylo/h7lib.py`, `analysis_corpus/common.py`(`load_pool`, `sample_pool`, `norm`): import만.
   - `analysis_v12/pair_table/pair_v10_v11.py`(`PAIRS`, `pair_stats` 옮겨 씀, import 금지).
   - 오차 겹침의 바깥 분기 참고값: `out/v12/H12/rt_oof.npz`의 `M_RTS`, `out/v12/H8/lm_oof.npz`의 `M_LMS`(읽기만).
   - `tools/exp_queue/README.md`(expq 요청 형식). 데이터셋 업로드 선례: `analysis_v11/H10_deb_feat_lr/design.md` 162행.

## 1단계: 코드와 CPU 점검
1. `fetch_model.py` (.venv 또는 torch venv, `huggingface_hub.snapshot_download`): `StyleDistance/styledistance`, `revision="b7df5f0b0480773c097ba3121d83ca32b71015ca"`, `allow_patterns`는 설계 2장의 파일 목록만, 저장 `out/v14/H1/styledistance/`. 설계 F1 점검(`auto_map` 없음, `RobertaModel`, 평균 풀링, `.py`·`.bin`·`.pkl` 없음)과 `model.safetensors` sha256, README의 `license: mit` 줄을 로그에 적는다. 인증 토큰·개인 정보는 보내지 않는다. **`trust_remote_code`는 어디에서도 쓰지 않는다.**
2. `prep_pool.py` (.venv): 설계 3.1대로 `load_pool()` → `sample_pool(pool, 2000, seed=0)` → `out/v14/H1/pool_sample.parquet`(풀 `id`, `model`, `text`, text sha1). 풀 `id`를 얻으려면 `load_pool(columns=("id", "text", "model", "match_weight"))`처럼 열을 더해도 되지만, 뽑는 논리(필터, groupby 순서, rng)는 그대로다. R8(라벨당 2,000, train 정규화 텍스트와 겹침 0, 다시 뽑아 같음). 끝 표시 `### H1 표본 끝`.
3. `embed.py` (**torch venv `out/v11/H4/smoke/venv/bin/python -I`**): 설계 3.2대로 train(oof_v10 ids 순서)·풀 표본·공개 test 3행 임베딩 → `out/v14/H1/se_emb.npz`. R2(앞 64행 배치 1 vs 배치 32 재계산, ≤ 1e-4), R3(모델 카드 위젯 예시 1·2 코사인 비교, 기록), R7(정렬·유한·노름 > 0), 잘린 행 수, 걸린 시간을 로그에. 중간 저장(예: 풀 5,000행마다 `out/v14/H1/emb_parts/`)을 두어 실패 뒤 이어 할 수 있게 한다. 끝 표시 `### H1 임베딩 끝` / 실패 `### H1 임베딩 실패`.
4. `h1se_lib.py`: `h12lib.py`를 복사해 입력 로딩(`se_emb.npz`, 풀 문체 27개는 `h7lib` 함수로 풀 텍스트에서 계산)과 `lr_oof`(fold 밖 train 행 가중치 12 + 풀 전부 가중치 1, L2 정규화 → (잔차) → Scaler → LR, R6 누수 수)를 바꾼다.
5. `h1se_eval.py` (.venv): `h12_eval.py`를 복사해 설계 5.1(P0 (a) 단독·쌍 AUC, (b) 오차 겹침 표, (c) 내용 분리 점검)·5.2(군 BASE, SES, SER, SET, STYP, STY, w 표, nested w, C 표)·6장 표, R1·R1b·R5·R6·R7·R9. 출력 끝 "== 판정 입력" 절: 설계 7장 P0-1·P0-2·P0-3, C1, C5, G1의 값과 기준 대비 참/거짓을 한 줄씩. 저장 `out/v14/H1/se_oof.npz`(ids, y, fold, M_*·T_*·lp_*, w, c). 끝 표시 `### H1 평가 끝`, 실패 `### H1 평가 실패`. 재현 점검(R5 제외)이 어긋나면 실패 표시 후 종료 코드 2. `--selftest`(가짜 768열, w = 0 → 모든 Δ 정확히 0), `--quick`(bootstrap 100회).
6. `sim_h1se.py` (.venv): `sim_h12.py`를 복사해 군만 BASE · SES · SER로(M은 `out/v14/H1/se_oof.npz`, w 0.1). R4(기준 `out/v12/H12/sim_runs.csv` BASE 줄)를 먼저 확인. "== 판정 입력" 절에 C2(Δ̄ > 0)·C3(P7 최솟값 ≥ −0.0030) 값과 참/거짓, 기각 규칙(Δ̄ < −0.0020)도. 반복별 값 `out/v14/H1/sim_runs.csv`. 끝 표시 `### H1 시뮬레이션 끝` / `### H1 시뮬레이션 실패`. `--selftest`(w = 0).
7. `run_h1se.sh`: `run_h12.sh` 틀. `set -euo pipefail`, `OMP_NUM_THREADS=4`, `.venv/bin/python -I -W ignore`로 h1se_eval.py → sim_h1se.py, 각 로그에 쓰고, `logs/run_h1se.log` 마지막에 `### H1 run 끝` / `### H1 run 실패`. 인자 `selftest`면 `--selftest`로(출력 `out/v14/H1/selftest/`). 임베딩은 이 스크립트에 넣지 않는다(따로 작업).
8. 작은 점검(selftest 전, 로컬에서 가볍게): `embed.py`를 train 앞 32행으로만 도는 `--limit 32` 옵션으로 확인해도 된다(1분 안, 1코어). 큰 계산은 모두 expq로.

## 2단계: 실행 (모두 expq `cpu`, GPU 없음)
| 순서 | 작업 | cmd | est_mem_gb | est_cores | timeout_h |
|:-:|---|---|---|---|---|
| 1 | 모델 받기 + 풀 표본 | `fetch_model.py` → `prep_pool.py` | 2 | 1 | 1 |
| 2 | 임베딩 (약 3.9만 행, 약 15~45분 추정) | `embed.py` | 4 | 4 | 4 |
| 3 | selftest | `bash analysis_v14/H1_style_emb/run_h1se.sh selftest` | 4 | 4 | 2 |
| 4 | 본 평가 | `bash analysis_v14/H1_style_emb/run_h1se.sh` | 4 | 4 | 3 |

- 공통: `requester_name` "v14 실험 H1", `requester_dispatch` = **네 dispatch id**, `log`는 작업마다 다른 경로(`analysis_v14/H1_style_emb/logs/…`), `outputs`, `done_marker`, `fail_marker`를 넣는다.
- 각 작업마다 PROTOCOL 'S3의 큐 반영 확인: expq'를 그대로 한다(submit 종료 코드와 작업 id, 1분 안에 `cpu_queue.md` 줄, running이면 `ps`·로그 크기, done 뒤 산출물 시각·끝 표시·Traceback 없음). 기다릴 때는 백그라운드 명령을 쓰고 orca 메일 폴링은 하지 않는다.
- P0가 거짓이어도 평가·시뮬레이션은 끝까지 돌리고 그대로 보고한다(판정은 S2).

## 3단계: 보고
1. `analysis_v14/H1_style_emb/result.md`: 실행 정보(expq 작업 id·시간·메모리, 확인 내용, 모델 sha256·라이선스), 재현 점검 표(F1, R1~R9, selftest), P0 표((a) 단독 BA·쌍 AUC, (b) 오차 겹침 표 전체·목표 4쌍 행, (c) 내용 분리), 군별 표, Δ 표(SES − STYP 포함), 설계 6장 표, test 경로 표, 판정 입력 표(설계 7장 각 조건의 값과 참/거짓). 숫자는 로그에서 그대로 옮긴다. 결론은 쓰지 말고 "판정은 S2"라고 적는다. 추측에는 "(추정)".
2. 커밋: 자기 파일만(`analysis_v14/H1_style_emb/` 아래 네가 만든 코드·로그·result.md). `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, 푸시 전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase`). 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. design.md·spec_S3.md는 S2 파일이니 건드리지 않는다. `out/`은 커밋하지 않는다. 모델 파일은 커밋하지 않는다.
3. S2에 `worker_done`으로 보고한다(본문: 무엇을 했는지, P0·판정 입력 숫자 요약, result.md 경로). 실행이 끝났으면 `--outcome succeeded`.

## 채택 뒤 추가 일 (S2가 send로 지시할 때만)
- 설계 8장: 비공개 데이터셋 `blkbeansoymilk/ntl-styledistance-v14h1` 업로드(expq cpu, `--public` 쓰지 않음), `make_v14_H1.py`로 `name_that_llm_v14_H1.ipynb`, `analysis_v14/H1_style_emb/kernel/`(`kernel-metadata.json` id `blkbeansoymilk/name-that-llm-v14-h1`, `"is_private": true`, `dataset_sources`에 새 데이터셋 추가, 나머지는 `analysis_v11/v11_final/kernel/kernel-metadata.json`과 같게; 노트북 사본은 바이트까지 같게). v11과의 diff, JSON 유효성, 로컬 점검(X_train ≤ 1e-4, M2·SK ±0.0005, 공개 test 3행)을 로그로 남긴다.
- **커널 push·실행, Kaggle 제출은 하지 않는다.** S1이 정한다.

## 규칙
- 파일 위치: `analysis_v14/H1_style_emb/`, 산출물 `out/v14/H1/`, 노트북이면 `name_that_llm_v14_H1.ipynb`.
- 패키지: 공유 `.venv`와 torch venv(`out/v11/H4/smoke/venv`)만 쓴다. 설치하지 않는다.
- 실행 큐: CPU·Kaggle 커널·1GB 넘는 작업은 expq(PROTOCOL 'expq 요청'). 이 실험은 Colab·GPU를 쓰지 않는다(필요해지면 S2에 먼저 ask; Colab은 **S4 `ctx_ea59e09f0ee3`** + `out/orchestration/requests.md` 기록).
- 요청 본문(expq는 `requester_dispatch`)에는 반드시 너 자신의 dispatch id를 넣는다.
- 다른 가설 세션의 파일은 고치지 않는다(import·복사·읽기만). 기존 파일 삭제·통째 덮어쓰기는 하지 않는다(필요하면 S2에 ask).
- 하위 에이전트(Agent 도구)·helper worker는 쓰지 않는다.
- 재현 점검이 어긋나거나 막히면 S2에 `send --type escalation`, 질문은 `ask`. 숫자에는 그 양의 이름을 붙이고, 추측에는 "(추정)".
