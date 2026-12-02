# 실험 14-H18 결과 (S3 기록): 품사·의존 관계 n-gram 분기

작성: S3 "v14 실험 H18" (dispatch ctx_5eedcf6474e8), 2026-12-03. 설계: `design.md` (S2 ctx_a441280aa1b0).
**판정은 쓰지 않습니다(S2가 합니다).** 숫자는 로그에서 그대로 옮겼습니다.

## 요약

- **P0a에서 P0-1a가 거짓입니다.** 부분 표본(라벨당 1,000행, 18,000행)으로 학습한 H18 fold 0 단독 BA는 **0.3222**입니다(기준 ≥ 0.45). 같은 18,000행에 v8 노트북 피처 + 문체 블록을 쓴 참고 NG1k의 fold 0 BA는 **0.4537**입니다.
- 설계 5.3절 진행 규칙과 S3 스펙 2단계대로 **P0b(나머지 70,107행 태깅, 5 fold, TP)와 main(H18s, 평가, G2 시뮬레이션)은 돌리지 않았습니다.** 그래서 P0-1 ~ P0-3, P0-P0 ~ P0-P1, TP(H18), C1 ~ C6, PC1 ~ PC6 숫자는 없습니다.
- 재현 점검 R1 ~ R8은 모두 맞았습니다(selftest와 P0a 로그).

## 실행 기록 (expq `cpu`)

| 단계 | 작업 id | 시작 → 끝 | 걸린 시간 | 최대 RSS | 결과 | 로그 |
|---|---|---|---|---|---|---|
| selftest | `v14_h18_selftest` | 2026-12-03 08:01:21 → 08:02:21 | 1분 0초 | 1.59GB | failed: `tag.py`가 상대 경로에 `relative_to`를 써서 meta 기록 중 ValueError (태그 파일은 써짐) → 고침, 그 파일은 지우고 다시 태깅 | `logs/run_h18_selftest.log` |
| selftest | `v14_h18_selftest_r2` | 08:02:52 → 08:09:03 | 6분 11초 | 1.57GB | failed: `sim_h18p.py`에서 내 `h18plib.load_oof`가 H1 `common.load_oof`를 가림 → `load_syn_oof`로 이름 바꿈. 그 앞 단계(sample, tag selftest, train·작은 풀 태깅, fit selftest, p0_eval, h18_eval, sim_h18, h18p_eval)는 모두 통과 | 같음 |
| selftest | `v14_h18_selftest_r3` | 08:09:53 → 08:21:07 | 11분 14초 | 1.57GB | 스크립트는 끝까지 통과(`### H18 run selftest 끝`, 모든 단계 끝 표시·Traceback 없음). expq는 "산출물이 실행 전 파일" 사유로 failed 표시: `tags/train.jsonl.gz`는 r2(08:03:51)에서 만들었고 r3은 이미 있어 건너뜀 | 같음 |
| P0a | `v14_h18_p0a` | 08:09:53 → 08:15:31 | 5분 38초 | 3.61GB | done | `logs/run_h18_p0a.log` |
| P0b | (안 함) | — | — | — | P0-1a 거짓 | — |
| main | (안 함) | — | — | — | P0-1a 거짓 | — |

- selftest r3과 P0a는 expq가 함께 돌렸습니다(둘 다 가벼운 작업). 둘이 함께 쓰는 입력(`sample.npz`, `tags/in_*.jsonl.gz`)은 r3의 `sample` 단계가 같은 내용으로 다시 썼습니다(표본 뽑기는 결정적, R8로 확인).
- P0a 안 단계: `tag pool_p0a` 18,000행 115.8초(155.4행/초, 프로세스 2개, 최대 RSS 본 0.248GB·자식 0.322GB), `h18_fit p0a` 3.6분(벡터화 30초, fold 0 fit 0.47분·liblinear 반복 27·학습 행 20,159·nnz 21.7M·그때까지 최대 RSS 1.21GB, NG1k 2.58분, 전체 최대 RSS 3.61GB는 NG1k의 노트북 셀 실행).
- 태깅 실측: train 2,699행 15.6초(토큰 363,362, 문장 13,138), selftest 풀 900행 5.3초. 빈 지문 0, 기호 안 공백 0. 설계 추정(1,000행당 약 9.6초, 프로세스 1개)보다 빨랐습니다(프로세스 2개로 1,000행당 약 6.4초).
- 실행 때 저장소 HEAD는 8ef3154(r1), 7b4c47b(r2), 2d16319(r3·P0a)였고, H18 코드는 아직 커밋 전이었습니다(이 기록과 함께 커밋한 파일과 같음).

## 재현 점검 (설계 6.3절)

| # | 점검 | 값 (로그) | 결과 |
|:-:|---|---|---|
| R1 | V11 4B 단독 / M1 / M2 / SK | 0.6072 / 0.6342 / 0.6420 / 0.6446 | 맞음 (`h18_eval_selftest.log`, `h18p_eval_selftest.log`) |
| R2 | w = 0 (주), β = 0 (부) | argmax 다른 지문 M2 0, SK 0 / 게이트 뒤 0, SK 0, G′ − G 최대 4.4e-16 | 맞음 |
| R3 | test 경로 V11 = `out/v12/H3/sim_runs.csv` BASE | (scen, seed) 302개, 최대 절대 차이 0 | 맞음 (`sim_h18_selftest.log`, `sim_h18p_selftest.log`) |
| R4 | D10: fold 0 단독 BA / 고침 수 / (a) 고침·망침 / (b) 전체 SK Δ | 0.5426 / 40 / 2·4 / −0.0004 | 맞음 (`p0_eval_selftest.log`, `h18_eval_selftest.log`) |
| R4 | NG10: 같은 순서 | 0.4796 / 35 / 1·5 / −0.0044 | 맞음 |
| R5 | gem A / S, V11 쌍 안 정확도 / 쌍 AUC | 226 / 215, 0.6465 / 0.6913 | 맞음 |
| R5 | D4P 4쌍 게이트 뒤 / SK, NGP 4쌍 게이트 뒤 / SK | 0.6457 / 0.6472, 0.6416 / 0.6446 | 맞음 (`h18p_eval_selftest.log`) |
| R5 | D4P gem 섞은 쌍 안 정확도 / 섞은 쌍 AUC / gem만 SK, NGP 같은 값, n-gram v8 gem 단독 쌍 AUC | (0.6698, 0.6936, 0.6461), (0.6233, 0.686, 0.6435), 0.6446 | 맞음 (`p0_eval_selftest.log`) |
| R6 | 누수: fold 0 학습 train 행 중 fold 0 지문, 프롬프트 겹침 | 0, 0 (selftest 작은 경로, P0a fold 0) | 맞음 (`h18_fit_selftest.log`, `h18_fit_p0a.log`) |
| R6 | TP fit: fold 0 sel 행 수, 학습 행 중 sel 밖 fold 0 행, sel 행이 fold 0 밖 | 167 (기대 167), 0, 0 | 맞음 (`h18_fit_selftest.log`, 작은 경로) |
| R7 (i) | spaCy / 모델 / 파이프 | 3.8.18 / 3.8.0 / tok2vec·tagger·parser·attribute_ruler | 맞음 (`tag_selftest.log`) |
| R7 (ii) | 200행을 프로세스 1개·2개로 태깅한 뷰 문자열 | 다른 행 0 | 맞음 |
| R7 (iii) | 뷰별 기호 수 = spaCy 토큰 수 + 문장 표시 수(arc는 공백 토큰 뺌) | 어긋난 행 0, 기호 안 공백 0 | 맞음 |
| R7 (iv) | `s2_ref.py`의 v8 fold 0 TP를 같은 `tp()`로 재현 | R 373행, BASE 0.2225 → D3 0.3110, ΔTP +0.0885 | 맞음 (`p0_eval_selftest.log`) |
| R8 | 본 표본 행 수 / 라벨 순서 = `out/pool/cache_n5000/y_pool.npy` / 문체 40행 = 캐시 | 88,107 / 같음 / 같음 | 맞음 (`h18_fit_sample.log`) |
| R8 | prompt_canon 행 대응 (데이터 셀 그대로 뽑은 표본 = prompt_canon 열을 더해 뽑은 표본) | 같은 행·같은 순서 | 맞음 |
| R8 | P0a 부분 표본 라벨마다 1,000행 | 18,000행, 라벨별 모두 1,000 (나머지 70,107행) | 맞음 |
| 기타 | FUNCTION_WORDS(노트북 셀) = tag.py FW, train id·라벨 순서 = `oof_v10.npz` | 89개 같음, 같음 | 맞음 |
| 기타 | selftest 작은 경로 fold 0 fit 두 번 점수 차 (결정성, `random_state=0`) | 0 | 맞음 |

## P0a (설계 5.3절, 실행 전 고정)

| # | 조건 | 값 | 기준 | 참·거짓 |
|:-:|---|---|---|---|
| **P0-1a** | 부분 표본(라벨당 1,000, 18,000행) H18 fold 0 단독 BA (z argmax, 540행) | **0.3222** | ≥ 0.45 | **거짓** |
| 참고 | NG1k: 같은 18,000행, v8 노트북 4뷰 + 문체 27개(어휘도 이 18,000행으로 fit), fold 0 단독 BA | 0.4537 | — | — |

- 진행 규칙(설계 5.3절): "P0-1a 거짓 → 기각, 멈춤". P0b·main을 돌리지 않았습니다.
- 참고 비교(로그 값): 본 표본(88,107행) v8 n-gram fold 0 단독 BA는 0.4796(설계 2.2절)입니다. 같은 부분 표본에서 v8 피처는 0.4537, 구문 4뷰는 0.3222로 0.1315 낮습니다.

### P0a 특징 (설계 3.3절, 어휘는 18,000행으로 fit)

| 뷰 | n-gram | max_features | 무게 | 특징 수 | 풀 nnz (행당) | train nnz |
|---|---|---|---|---|---|---|
| tag | 1–4 | 200,000 | 1.0 | 81,615 | 6.05M (336) | 0.90M |
| frame | 1–4 | 200,000 | 1.0 | 200,000 | 6.70M (372) | 0.99M |
| dep | 1–3 | 100,000 | 0.7 | 15,178 | 3.90M (216) | 0.58M |
| arc | 1–2 | 100,000 | 0.7 | 21,892 | 2.72M (151) | 0.40M |
| 합계 | | | | 318,685 | 19.36M | 2.87M |

- NG1k(v8 노트북 피처): 특징 439,142, 풀 nnz 39.4M, liblinear 반복 28.
- selftest 200행 기준 뷰별 서로 다른 기호 수: tag 45, frame 136, dep 44, arc 511.

### 태깅 정보 (함께 보고, 판정 안 함)

- 평균 토큰 / 문장 수: train 134.6 / 4.87, P0a 부분 표본 134.3 / 5.35.
- 라벨별 (평균 토큰, 평균 문장), P0a 부분 표본: gpt-5.5 (133.2, 5.31), gpt-5.6-luna (137.4, 6.03), gpt-5.6-sol (143.5, 6.38), gpt-5.6-terra (138.1, 5.66), gpt-6-astra (136.8, 6.64), gemini-3.1-pro-preview (127.3, 5.6), gemini-3.6-flash (124.3, 5.06), gemini-3.7-flash (123.9, 4.81), gemini-3.8-flash (114.8, 4.71), claude-fable-5 (135.2, 5.0), claude-opus-4-6 (135.4, 4.73), claude-opus-4-8 (146.9, 5.11), claude-opus-5 (145.5, 5.55), claude-sonnet-5 (140.6, 4.59), qwen3.8-max (127.8, 5.23), glm-5.3 (136.2, 5.29), glm-5.3-flash (141.2, 5.32), kimi-k3 (129.2, 5.28).

## 없는 숫자 (돌리지 않음)

- 주 셀 P0-1 ~ P0-3, 부 셀 P0-P0 ~ P0-P1, TP(H18 BASE → D3, ΔTP), 뷰 하나씩 뺀 fold 0 BA: P0b를 돌리지 않아 없습니다.
- C1 ~ C6, PC1 ~ PC6, 8장 요약 표·8쌍 표·G2 시나리오별 Δ: main을 돌리지 않아 없습니다.
- selftest의 평가 경로 숫자(구문 분기 자리 = v9 4B 가짜 입력)는 경로 점검용이라 옮기지 않습니다(로그 `*_selftest.log`).

## 설계와 다르게 한 점

- 태그 파일을 설계 5.2절의 `tags/pool5000.jsonl.gz` 하나 대신 `tags/pool_p0a.jsonl.gz`(18,000행)와 `tags/pool_rest.jsonl.gz`(나머지, 만들지 않음)로 나눴습니다. 행 키(`p<표본 행 번호>`)로 합치므로 내용은 같습니다.
- H18s 표본(3.6절)은 본 표본 전체에서 prompt_canon 키 80%를 한 번 뽑게 구현했습니다(H10s 방식). main을 돌리지 않아 쓰이지 않았습니다.
- tag.py는 뷰 기호 안에 공백 문자가 있으면 "␣"로 바꾸게 했습니다(공백으로 뷰를 나누므로). 실측 0건이라 결과에 영향이 없습니다.

## 파일

| 파일 | 내용 |
|---|---|
| `tag.py` | spaCy 태깅(venv_spacy), 하위 명령 `run`, `selftest`(R7 i ~ iii) |
| `h18_fit.py` | 표본 재현(R8), 벡터화, fold fit, TP fit, 뷰 뺀 fit, H18s, NG1k. 하위 명령 `sample`, `selftest`, `p0a`, `p0b`, `main_s` |
| `h18common.py`, `p0_eval.py`, `h18_eval.py`, `sim_h18.py`, `h18plib.py`, `h18p_eval.py`, `sim_h18p.py` | H15 평가 틀을 복사해 입력·군 이름·P0(P0-1a, P0-P0, TP, R7 iv)만 바꿈 |
| `run_h18.sh` | `selftest`, `p0a`, `p0b`, `main` |
| `logs/` | 단계별 로그 |
| `out/v14/H18/p0a.json`, `fit_info.json`, `p0a_fold0.npz` | 판정 입력 숫자(P0-1a, NG1k), fit 정보, P0a fold 0 점수 |

## 디스크 삭제 후보 (삭제하지 않음, `out/v14/H18/`, 합계 371MB)

| 경로 | 크기 | 다시 만들기 |
|---|---|---|
| `out/v14/H18/venv_spacy/` | 316MB | S2가 설치(`venv_spacy_freeze.txt`로 재설치). 채택 시 커널용으로 필요할 수 있었으나 P0a 거짓 |
| `out/v14/H18/tags/` | 38MB | `run_h18.sh selftest`·`p0a`로 다시 만듦(입력 `in_*.jsonl.gz` 포함, 지문 원문 사본) |
| `out/v14/H18/sample.npz`, `sample_prompt_canon.parquet` | 15MB, 472KB | `h18_fit.py sample` |
| `out/v14/H18/selftest/`, `sim_runs*_selftest.csv`, `*_selftest.json` | 약 1.6MB | `run_h18.sh selftest` |
| `out/v14/H18/input_1118/` | 심볼릭 링크 | `h18_fit.py`가 만듦 |
