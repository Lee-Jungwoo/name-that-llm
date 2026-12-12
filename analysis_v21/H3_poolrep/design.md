# v21-H3 design: Pool 단계 재현기 (결과 전 커밋)

- 날짜: 2026-12-12 22:5x KST. T1 워커, task `task_cda290f150ac`, dispatch `ctx_7fcda9996c3b`. 상위 S1 `ctx_e33261833b1a`.
- 근거: S8 28회 `out/orchestration/reflection_20261212-2220.md` 1.4 · 3.1, R71. v19-H9 LB 0.729 → 0.629(−0.100, `analysis_v19/H9_av22/result.md`).
- **비교 기준(R18)**: v21 = Av734p20(`ntl-v20-h19-av734p20` v1, LB 0.734). 사본 노트북 `analysis_v20/H19_av734/kernel_Av734p20/ntl-v20-h19-av734p20.ipynb`(셀 번호는 0부터, 우리 assert 셀 8이 들어가 공개 원본 `src/`보다 하나씩 밀림. 원본 셀 8 · 23 · 24 · 37 = 사본 셀 9 · 24 · 25 · 38).
- **가설 한 줄**: Open Pool 판에 따라 바뀌는 칸을 CPU로 다시 돌리면 판 22가 판 20보다 나쁘게 나오고(−0.100과 부호 일치), 그 재현기로 pool 후보를 고를 수 있다.
- **외부 가중치**: 없음. 외부 자료: `crtproduction/name-that-llm-open-pool` 판 22(올린 이 crtproduction, CC BY-SA 4.0, `ntl_open_pool.parquet` 169,394,683 바이트, 2026-12-08 04:44 UTC, 348,023행) — 관문 측정용으로 다시 받음. 판 20 = 우리 사본 `blkbeansoymilk/ntl-open-pool-v20`(245,586행, 로컬 같은 바이트 `data/open-pool-v13/ntl_open_pool.parquet`). `dhruvtibarewal/nlm-matched-clean`(MIT, 로컬 `data/nlm-matched-clean/`, `matched_counts`용). train 글은 밖으로 보내지 않음.

## 1. 읽기 표: pool이 들어가는 길 (결과 전, 코드 읽기)

| 사본 셀 | 무엇 | pool 입력 | 출력 | 그 출력을 쓰는 곳 | 블렌드 무게 · 몫 |
|---|---|---|---|---|---|
| 8 (우리) | assert | 파일 행 수만 | 없음 | — | 0 |
| 9 (원본 8) | `open_pool` 읽기 → `flag_train_prompt_regen` 거름 → `/kaggle/working/open_pool.parquet`(= `POOL`) | 판 20 전체 | `POOL` 파일 | **아무 데도 안 씀**(아래 셀 27 인자에 없음) | 0 |
| 9 (원본 8) | `draw(g, matched_counts)` → `/kaggle/working/extra_matched.parquet`(= `EXTRA`) | 위 거른 pool, `match_weight` | `EXTRA` 파일 | **아무 데도 안 씀** | 0 |
| 24 (원본 23) `infer.py` | `--extra`(extra_w 0.5) → TF-IDF LR · svc4 · distort 맞춤, `--pool` → svc4 맞춤(pool 몫 0.35) | 인자로 받을 때만 | `LP['tfidf']`, `LP['svc4']`, `LP['distort']` | 셀 27이 `--extra` · `--pool`을 **넘기지 않고** `--tfidf_w 0 --distort_w 0 --svc_w 0` → 세 맞춤 모두 건너뜀(tfidf는 0 행렬) | 0 |
| 24 `infer.py` `--prefit_core` | `ntl660_readout.core_votes(PREFIT)`: svc4 ×12.0, tfidf ×0.25, distort ×0.10 | **pool v13(190,588행)로 밖에서 미리 맞춘 고정 묶음**(`ntl666-prefit`, `provenance.pool_rows == 190588`, `dataset_version == 13` assert, `lightningv08/ntl-olmo2-native24-final-inference-assets`) | `LP['svc4'/'tfidf'/'distort']` | `blend()`: `sum(LP)/active` | svc4 12.0 · tfidf 0.25 · distort 0.10 (log-softmax 배수). **실행 중 pool과 무관** |
| 25 (원본 24) `comp_stack.py` | `load_extra_passages()`(pool 글롭 포함), LinearSVC, `NTL_POOL` 가짜 test | 글롭으로 직접 | `comp_logit.npy` | 셀 26 `COMP_SEC = 0.0`("comp stack disabled"), 노트북 어디에서도 `comp_stack.py`를 실행하지 않음, 셀 27 `--comp_w 0.0` | 0 |
| 28 | `POOL` · `EXTRA` 파일 지움 | — | — | — | — |
| 37 (원본 36) | GPT 넷 태그 LM, same-prompt TF-IDF | **test 글만**(pool 없음) | 결정 층 | — | pool 무관 |
| 38 (원본 37) | `FAST_COMMIT`일 때만 train으로 CPU LinearSVC 맞춰 가짜 제출 | train만 | 커밋 짧은 길의 submission | 채점 런은 `FAST_COMMIT = False`라 안 돎 | 0 |

- 셀 9 · 24 · 25 · 37 · 38 밖에서 pool을 읽는 곳: 셀 6 · 7(장착 점검, 파일 있음만), 셀 3(커밋 짧은 길 입력 점검). 예측에는 안 들어감.
- Av22c(v19-H9, Av20c 바탕)도 같은 구조입니다(`COMP_SEC = 0.0`, `--svc_w 0`, `--pool` · `--extra` 없음; 사본 셀 8 · 24 · 25 · 26). 공개 원본 V46(`src/`)도 같습니다. 곧 **이 구조는 우리가 만든 것이 아닙니다.**
- **읽기의 결론(코드 사실)**: v21 채점 길에서 실행 중 pool(판 20 · 22)이 예측에 닿는 길은 없습니다. pool에 기대는 유일한 블렌드 칸은 pool v13으로 밖에서 미리 맞춘 prefit core(svc4 ×12)이고, 이 칸은 판 20 → 22 교체에 따라 바뀌지 않습니다. S8 28회 1.4의 "pool은 노트북 안에서 다시 맞추는 TF-IDF · LinearSVC 칸에 들어간다"는 코드가 있지만 무게 0 · 인자 없음 · 실행 안 함으로 꺼져 있습니다.

## 2. 재현기 (바꾸는 요소 하나: pool 판)

- `pool_rep.py`: (a) 사본 노트북에서 셀 9 pool 블록을 **글자 그대로** 떼어 판 20 · 22로 돌리고, 벽시계 · 최대 RSS를 잽니다(R43 장부). (b) 노트북 전체를 정적으로 훑어 `POOL` · `EXTRA` · `open_pool.parquet` · `extra_matched.parquet` · `NTL_POOL` · `comp_stack.py` 참조와 셀 27 `infer.py` 인자(`--pool`, `--extra`, `--svc_w`, `--tfidf_w`, `--distort_w`, `--comp_w`, `COMP_SEC`)를 기계로 뽑아, "pool 의존 출력 중 블렌드에 닿는 것" 집합을 만듭니다. (c) 그 집합의 출력만 B0 5 fold로 재현합니다.
- 평가: train 2,699행 B0 prompt-grouped 5 fold(`tools/eval/ntl_eval.py`). (i) 칸 단독 BA, (ii) A 근사 스택(v20-H7 L24 세 칸 B0 정직 OOF, `judge_h20.py` `load_base` 꼴)에 그 칸을 넣은 BA.
- **(b)의 집합이 비면**(1장 읽기대로), 판 20 · 22의 블렌드 입력은 바이트가 같고 (i) · (ii) 모두 판 20 재현 = 판 22 재현입니다(Δ ≡ 0, 고침 0 / 망침 0, f = 0). 이때는 맞춤을 돌리지 않습니다(돌려도 블렌드에 안 들어가는 칸을 재는 것이라 대리가 아님).

## 3. 교정 관문 (결과 전 고정)

- PASS: 판 22 재현 − 판 20 재현의 paired Δ ≤ −2 SD(SD = √(f/1600), `tools/workflow/mde.py`; f = 두 재현 예측이 다른 행 비율) **이고** f > 0.
- FAIL: 그 밖. 특히 (b)의 집합이 비어 두 재현이 같은 예측을 내면(f = 0, Δ ≡ 0) **FAIL**로 둡니다(부호를 맞히지 못함; SD 0인 퇴화 경우를 PASS로 세지 않음).
- FAIL이면 4(후보 셋)를 하지 않고 닫습니다. result.md에 −0.100의 원인 후보를 "(추정)"으로 적습니다. 1장 읽기대로면 "뒤쪽 미리 학습 층과의 어긋남"은 원인이 될 수 없습니다(pool이 어떤 칸에도 닿지 않음). 대신 남는 후보: 채점 런 사건(칸 실패 · 시간 초과), 셀 9가 노트북 프로세스에 남기는 메모리(판 22가 행 42 % 많음)로 뒤 칸이 메모리에 걸림. (a)의 RSS 숫자를 함께 적습니다.

## 4. 후보 셋 (관문 PASS일 때만)

- ① 판 20에서 train-vs-source AUC > 0.9 출처 뺀 판, ② 판 20 + adisak 110,836행(`adisak/name-that-llm-generated-passages-18-models` 12-03 판, CC BY 4.0, reroute 위험 1,776행 뺌), ③ 판 20 + 판 22 증분 중 claude_code_gen.
- 제안 문턱: 대리 Δ ≥ +2 SD이고 맞춤 시간 < 판 20의 1.2배 → "그 pool 사본 커밋 → 제출 1회" 제안(S1). 모두 2 SD 안이면 닫음.

## 5. 예산 · 시간

- CPU: (a) 판마다 1분 안(추정), 1코어, RAM ≤ 4 GB(추정) → expq cpu 작업 하나. 관문 PASS일 때만 맞춤(4 ~ 5h, PC CPU 포함).
- GPU 0, 제출 0. 받기: 판 22 `ntl_open_pool.parquet` 169 MB(df 31 GB 남음 확인, 85 %).
- R43 장부: 칸을 더하지 않음. 셀 9 벽시계 · RSS만 적음.
- 삭제: 판정 뒤 받은 판 22 파일(`out/v21/H3/pool_v22/`)과 셀 9 재현 산출 parquet를 지우고 result.md "삭제함"에 적음.
