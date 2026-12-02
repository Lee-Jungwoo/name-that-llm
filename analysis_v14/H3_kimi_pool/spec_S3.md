# S3 "v14 실험 H3" 스펙: n-gram 분기의 kimi-k3 풀 행을 reasoning=high 정제 출처로 바꾸기

너는 S3 "v14 실험 H3"이다. 상위는 S2 "실험 설계 v14-H3"(dispatch **ctx_bf1c3524a6dd**)이다. 네 dispatch id는 시작 안내(preamble)에 있다. 모든 요청 본문(expq는 `requester_dispatch`)에 **네 dispatch id**를 넣어라.

## 먼저 읽을 것
1. `out/orchestration/PROTOCOL.md` 처음부터 끝까지. 그대로 따른다. 특히 "expq 요청", "**S3의 큐 반영 확인**", "저장소 규칙", "보고 규칙". 단, 기준 수치는 v10이 아니라 **v11**이다(게이트 뒤 OOF BA 0.6420 로컬, 게이트 + Sinkhorn 0.6446, Public LB 0.610). 파일 위치는 v14 규칙대로 `analysis_v14/H3_kimi_pool/`, 산출물 `out/v14/H3/`, 실험 기록 이름은 "실험 14-H3"이다.
2. `out/orchestration/spec_v14.md` (v14 규칙).
3. `/home/ubuntu/.orca/cli/bin/orca skills get orchestration`.
4. **설계: `analysis_v14/H3_kimi_pool/design.md`** — 이것대로 구현한다. kimi 풀 구성(2장), 표본·가중치 규칙(3장), 군(4장), 재현 점검(4.1), 지표(5장), 판정 기준(6장)이 모두 여기 있다. 고정값과 판정 기준은 고치지 않는다. 판정은 S2가 한다. 설계와 다르게 해야 할 이유가 생기면 바꾸기 전에 S2에 ask.
5. 참고 구현(**복사해서 바꾼다**. 다른 가설 파일은 import·복사·읽기만, 고치지 않음):
   - `analysis_v11/H9_aug_gemini/` (`h9_pool.py`, `h9_eval.py`, `run_h9.sh`, `result.md`, `design.md`): **n-gram 풀 표본을 바꾸는 바로 그 틀**이다. `setup_input`(11/18 판 심볼릭 링크 + md5), `ngram_cell`(표본 한 줄 바꾸기), `pool_weights`(R0/18/counts), `draw`·`check_aligned`(표본 점검), `cmd_prepare`, `fit_bal`, `cmd_repro`(fold 0 재현)를 복사해 `h3k_pool.py`를 만든다. 바뀌는 곳:
     - `ngram_cell(seed, kimi)`: 표본 한 줄을 `ng_pool = sample_pool(CFG["ngram_pool_per_label"], seed=<s>)` 다음에 `ng_pool = pd.concat([ng_pool[ng_pool.model != "kimi-k3"], KIMI_ROWS], ignore_index=True)`(KIMI_ROWS는 extra로 넣음, `match_weight` 1.0)로. kimi를 바꾸지 않는 판(점검용)은 v11 셀 그대로.
     - `cmd_kimi`(v11-H9 `cmd_filter` 자리): 설계 2장대로 `out/v14/H3/kimi_pool.parquet`(5,165행, 출처별 2,673 / 905 / 1,587)과 KH0용 `kimi_pool_high.parquet`(2,673행)을 만든다. 정규화 중복(5,165행 안, train, 11/18 풀 필터 뒤 kimi 밖 라벨)을 세고 0이 아니면 `### H3 실패`로 멈춘다. 행 수가 표와 다르면 멈춘다. D1 진단(단계별 행 수, 출처별 단어 수 평균, em dash 비율)도 출력.
     - 군: K0(시드 0, 5,165행), K1(시드 1, 5,165행), KH0(시드 0, 2,673행). C0 = `out/pool/ngram_oof_n5000_bal.npz`·`out/pool/cache_n5000`, C1 = `out/v11_H3/A1/…`(읽기만).
     - 출력·캐시는 `out/v14/H3/<군>/`, 입력 링크 폴더는 `out/v14/H3/input_1118/`.
   - `analysis_v12/H9_clean_pool_s1b/h9_eval.py`, `sim_h9.py`: **분기 하나를 바꿔 SK·bootstrap·쌍 표·G2 test 경로를 재는 틀**이다(그때는 DeBERTa를 바꿨다). 복사해 `h3k_eval.py`, `sim_h3k.py`를 만들고, **n-gram 로짓만 군별로 바꾸고 DeBERTa는 모든 군에서 H4**로 둔다. 판 효과 Δ = ½[(K0 − C0) + (K1 − C1)]과 시드 잡음(설계 4장)을 bootstrap 매 회·fold별·시뮬레이션 반복별로 계산한다.
   - `analysis_v12/H1_blend_w/h1lib.py`, `analysis_v11/H1_assign/common.py`, `analysis_pool/pool_oof.py`, `analysis_v11/H3_pool1125/h3_pool.py`, `analysis_corpus/common.py`, `analysis_v12/AUG_pairs/eval_generated.py`(`binary_transfer`, D2): import만. `analysis_v11/H6_gamma_nc/gamma_cell.py`: 읽어서 exec만(sim_h9.py와 같음).
   - `analysis_v12/pair_table/pair_v10_v11.py`(`PAIRS`, `pair_stats` 옮겨 씀).
   - `tools/exp_queue/README.md`(expq 요청 형식).

## 1단계: 코드와 가벼운 점검
1. `h3k_pool.py` 하위 명령: `kimi`, `check`(설계 R0·R2·R3·R4, 벡터화 없음), `repro`(R5: C0 캐시 fold 0 새 fit), `prepare <군>`, `fit <군>`. 끝 표시와 실패 표시는 `### H3 …`로 한다.
2. `h3k_eval.py`: 설계 5.1(V11, C0, C1, K0, K1, KH0의 M0·M1·M2·SK, 판 효과 Δ와 구간·P·fold, 시드 잡음, gpt-5.5 · kimi-k3 쌍 표(게이트 뒤·SK), 8쌍 표와 합·전체 오답, 18개 라벨 recall과 16개 라벨 평균, n-gram 단독 쌍 AUC·같은 프롬프트 짝 정확도), 5.2(D2~D5), R1·R7·R8. 출력 끝 "== 판정 입력" 절에 설계 6장 C1, C4, C5와 기각 규칙(Δ_SK ≤ 0)의 값과 참/거짓, 그리고 "쌍 AUC는 올랐는데 BA가 안 오름" 한 줄의 참/거짓을 적는다. 저장 `out/v14/H3/scores.npz`(군별 게이트 뒤·SK 점수, n-gram 로짓, y, ids). 끝 표시 `### H3 평가 끝`, 실패 `### H3 평가 실패`. 재현 점검(R7 제외)이 어긋나면 실패 표시 후 종료 코드 2. `--selftest`(K0 = KH0 = C0, K1 = C1 → 모든 판 효과 Δ 정확히 0), `--quick`(bootstrap 100회).
3. `sim_h3k.py`: 군만 V11 · C0 · C1 · K0 · K1 · KH0로. R6(V11 = `out/v12/H3/sim_runs.csv` BASE 줄, ≤ 1e-9)을 먼저 확인. "== 판정 입력" 절에 C2(판 효과 Δ̄ > 0)·C3(P7 최솟값 ≥ −0.0030) 값과 참/거짓, 기각 규칙(Δ̄ < −0.0020), m18 gpt-5.5 · kimi-k3 상호 오답. 반복별 값 `out/v14/H3/sim_runs.csv`. 끝 표시 `### H3 시뮬레이션 끝` / `### H3 시뮬레이션 실패`. `--selftest`.
4. `run_h3k.sh`(v11-H9 `run_h9.sh` 틀): `set -euo pipefail`, `.venv/bin/python -I -W ignore`, 단계 시각 줄 `### <시각> <단계>`, ERR trap `### H3 실패`. 인자 `check`면 kimi → check → repro → `h3k_eval.py --selftest` → `sim_h3k.py --selftest`(산출물 `out/v14/H3/selftest/`)까지, 인자 없으면 prepare·fit K0 → K1 → KH0 → `h3k_eval.py` → `sim_h3k.py`. 마지막 줄 `### H3 check 끝` / `### H3 끝`. 이미 있는 캐시·OOF는 건너뛴다(v11-H9 방식).
5. 큰 계산(풀 읽기 >1GB, 벡터화, fit)은 로컬에서 직접 돌리지 말고 모두 expq로. 문법 점검(`python -m py_compile`) 정도만 로컬에서.

## 2단계: 실행 (모두 expq `cpu`, GPU 없음)
| 순서 | 작업 | cmd | est_mem_gb | est_cores | timeout_h |
|:-:|---|---|---|---|---|
| 1 | 점검 + selftest | `bash analysis_v14/H3_kimi_pool/run_h3k.sh check` | 8.5 | 4 | 2 |
| 2 | 본 실행 (약 2시간 추정) | `bash analysis_v14/H3_kimi_pool/run_h3k.sh` | 8.5 | 4 | 5 |

- 1번이 통과(`### H3 check 끝`, Traceback 없음, R 점검 모두 통과)한 뒤 2번을 낸다.
- 공통: `requester_name` "v14 실험 H3", `requester_dispatch` = **네 dispatch id**, `log`는 작업마다 다른 경로(`analysis_v14/H3_kimi_pool/logs/run_h3k_check.log`, `logs/run_h3k.log`), `outputs`, `done_marker`, `fail_marker`를 넣는다.
- 각 작업마다 PROTOCOL 'S3의 큐 반영 확인: expq'를 그대로 한다(submit 종료 코드와 작업 id, 1분 안에 `cpu_queue.md` 줄, running이면 `ps`·로그 크기, done 뒤 산출물 시각·끝 표시·Traceback 없음). 기다릴 때는 백그라운드 명령을 쓰고 orca 메일 폴링은 하지 않는다. 다른 가설의 무거운 작업이 먼저 돌면 기다린다.
- 판정이 기각 쪽이어도 평가·시뮬레이션은 끝까지 돌리고 그대로 보고한다(판정은 S2).

## 3단계: 보고
1. `analysis_v14/H3_kimi_pool/result.md`: 실행 정보(expq 작업 id·시간·최대 메모리, 확인 내용), kimi 풀 표(D1), 재현 점검 표(R0~R8, selftest), 군별 표(M0, M1, M2, SK, fold별 SK), 판 효과 Δ 표(K0 − C0, K1 − C1, 판 효과, 시드 잡음, KH0 − C0, K0 − V11), gpt-5.5 · kimi-k3 쌍 표(게이트 뒤, SK, m18), 8쌍 표, 라벨별 recall, test 경로 표(시나리오별 판 효과 Δ, Δ̄ 구간, P7 최솟값), D2~D5, 판정 입력 표(설계 6장 각 조건 값과 참/거짓). 숫자는 로그에서 그대로 옮긴다. 결론은 쓰지 말고 "판정은 S2"라고 적는다. 추측에는 "(추정)".
2. 커밋: 자기 파일만(`analysis_v14/H3_kimi_pool/` 아래 네가 만든 코드·로그·result.md). `git add <경로들>` 뒤 `git commit -m ... -- <경로들>`, 푸시 전 `git pull --ff-only --rebase=false`(실패하면 `git pull --rebase`). 한국어 메시지, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. design.md·spec_S3.md는 S2 파일이니 건드리지 않는다. `out/`·`data/`는 커밋하지 않는다.
3. S2에 `worker_done`으로 보고한다(본문: 무엇을 했는지, 판정 입력 숫자 요약, result.md 경로). 실행이 끝났으면 `--outcome succeeded`.

## 채택 뒤 추가 일 (S2가 send로 지시할 때만)
- 설계 8장: 비공개 데이터셋 `blkbeansoymilk/ntl-kimi-pool-v14h3` 업로드(expq cpu, `--public` 쓰지 않음, 선례 `analysis_v11/H10_deb_feat_lr/design.md` 162행), `make_v14_H3.py`로 `name_that_llm_v14_H3.ipynb`, `analysis_v14/H3_kimi_pool/kernel/`(`kernel-metadata.json` id `blkbeansoymilk/name-that-llm-v14-h3`, `"is_private": true`, `dataset_sources`에 새 데이터셋 추가, 나머지는 `analysis_v11/v11_final/kernel/kernel-metadata.json`과 같게; 노트북 사본은 바이트까지 같게). v11과의 diff, JSON 유효성, 로컬 점검(후보 노트북 n-gram 셀 표본·fold 0 OOF = K0, ≤ 1e-6)을 로그로 남긴다.
- **커널 push·실행, Kaggle 제출은 하지 않는다.** S1이 정한다.

## 규칙
- 파일 위치: `analysis_v14/H3_kimi_pool/`, 산출물 `out/v14/H3/`, 노트북이면 `name_that_llm_v14_H3.ipynb`.
- 패키지: 공유 `.venv`만 쓴다. 설치하지 않는다.
- 실행 큐: CPU·Kaggle 커널·1GB 넘는 작업은 expq(PROTOCOL 'expq 요청'). 이 실험은 Colab·GPU를 쓰지 않는다(필요해지면 S2에 먼저 ask; Colab은 **S4 `ctx_ea59e09f0ee3`** + `out/orchestration/requests.md` 기록).
- 요청 본문(expq는 `requester_dispatch`)에는 반드시 너 자신의 dispatch id를 넣는다.
- 다른 가설 세션의 파일은 고치지 않는다(import·복사·읽기만). `data/`의 S5 파일은 읽기만 한다. 기존 파일 삭제·통째 덮어쓰기는 하지 않는다(필요하면 S2에 ask).
- 하위 에이전트(Agent 도구)·helper worker는 쓰지 않는다.
- 재현 점검이 어긋나거나 막히면 S2에 `send --type escalation`, 질문은 `ask`. 숫자에는 그 양의 이름을 붙이고, 추측에는 "(추정)".
