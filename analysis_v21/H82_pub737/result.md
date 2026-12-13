# v21-H82 결과: 요청한 "0.737" 둘은 실측 0.736 미만 — 실측 0.737은 상류 kirilltym **V27**, 그 사본 Avkir(v21-H41) 점검 PASS · 요청서 준비 (12-13 21:3x)

design `a102be2`(점수 조회 뒤에 씀, design에 명시). 서버 CPU 약 5분, 받기 약 1.4 MB(노트북 3개 + 메타), GPU 0, 제출 0, push 0.

## 판정 제안 (판정은 S1)

- **요청한 둘: 사본 안 함(R64 미충족).** 제목 "0.737"은 상류 kirilltym 커널 점수를 옮겨 적은 것이고, 두 커널 자기 실측은 0.736 미만입니다.
- **실측 0.737 = kirilltym `lora-glm-exact-prompt-matching-in-2-18-sets` V27**(run 381952214, "GLM, Kimi and ATLAS on close calls"). 저자 최신 V31은 **0.728**입니다. v21-H41 때 본 0.706은 그 뒤 V27 채점이 끝나며 0.737로 바뀌었습니다.
- **후보: Avkir(v21-H41 빌드, V27 셀 바이트 그대로)** — 다시 점검 PASS(`logs/check_h82.log`), 요청서 `req/avkir27.json`(FAST_COMMIT) · `req/submit_avkir27.json`(s1_decision). 오늘 칸(09:00 KST 전) R85 순위용 · R64 칸 후보로 S1에 올립니다. 기준 교체 · 최종 선택(R77) 근거는 아닙니다.
- 위험(H41 장부, 추정): 우리 노드 S10 6.7h이면 Kimi 문(3,000 s)이 안 열리고 ATLAS가 일부만 돕니다. 저자 채점 런도 같은 Kaggle T4×2라 같은 조건이었을 것으로 봅니다(추정). 결과 전 규칙: LB ≤ 0.733이면 R83 다음 가정 = "같은 바이트, 런 시간 차로 Kimi · ATLAS 건너뜀".

## 1. 공개 LB 실측 (`logs/web_viewmodel.log` · `web_kir.log` · `web_scores.log`, Kaggle 공개 웹 API 익명 조회)

| 커널 | 받은 판(현재) | 현재 판 실측 | 커널 최고 실측(판) | 제목 0.737의 정체 |
|---|---|---|---|---|
| kozykappa `ntl-atlas-pair-review-0-737-baseline` | V38(12-13 10:36 UTC, run 382196161) | 채점 중(제출 59803389, 점수 없음) | **0.730**(V13, run 376758507) | 본문 "supplied notebook has a reported public LB 0.737" — kirilltym V27을 가리킴 |
| aikhmelnytskyy `0-737-glm-kimi-atlas-tiebreak-lora24-cl5` | V28(12-12 21:12 UTC, run 381950670); V29(12-13 10:44) 상태 없음 | **0.734**(제출 59773297) | **0.735**(V23, IceFire v4 바탕 옛 판) | 본문 "kirilltym's notebook (LB 0.737)" — 그러나 바탕은 V31(0.728) |
| (상류) kirilltym `lora-glm-exact-prompt-matching-in-2-18-sets` | V31(run 381967601) | **0.728**(제출 59775007) | **0.737 = V27**(run 381952214) | — |

## 2. diff 표 (`diff_pub.py`, `logs/diff_pub.log`, `logs/diff_*_vs_V27.diff` · `_vs_V31.diff`)

| 판 | 계열 | 바탕과 다른 것 | 새 모듈 |
|---|---|---|---|
| kozy V38 | **V27 + ATLAS 쌍 재검토**(새 부품) | V27 대비 모듈 38 같음, `duel_apply.py` +23/−3, 새 `atlas_pair_review.py`, 코드 셀 +5줄. 기본 `ATLAS_REVIEW_MODE = "baseline"` = V27 결정 규칙(새 보정은 "shadow" 등 선택, 로컬 재생만, 저자 "95 % 구간 모두 0을 지남") | ATLAS pair review(꺼진 채 기본) |
| aikh V28 | **V31 + LoRA24 · cl5 동점 깨기**(새 부품) | V31 대비 모듈 28 전부 같음, 새 `cl1_load.py` · `cl5_infer_worker.py` · `cl6_worker.py`, 코드 셀 +281줄. 자기 학습 LoRA24(OLMo-2-7B · Gemma-3-4B · Llama-3.2-3B) + cl5(소형 5종)를 45분 배경으로 돌려 형제 동점(차 < 0.2, 확신 ≥ 0.7)만 바꿈. 입력에 `aikhmelnytskyy/name-that-llm-merged-part-01/02` | LoRA24 + cl5 tiebreak (V31 0.728 → 0.734) |
| 둘 vs Av734p20(V46) | 다른 계열 | kirilltym 계열 = IceFire Ember + DP(같은 prompt 정확 매칭) + GLM INT4 스트림 + (V27) Kimi INT3 · ATLAS 4B 결투; A의 GPT 문체 LM · 전체 글 머리 없음(H41 3장) | — |

- "무게만" 판이 아닙니다. 둘 다 새 모듈 판이지만 판 단위 실측이 0.736 미만이라 R64 사본 대상이 아닙니다. kozy V38(= V27 baseline 기본값)의 채점이 끝나면 V27 같은 바이트 재실행 잡음 눈금이 하나 생깁니다(ops_check가 볼 것).

## 3. 후보 Avkir 다시 점검 (`check_h82.py`, `logs/check_h82.log` == CHECK H82 PASS ==)

| 점검 | 결과 |
|---|---|
| A1 원본 V27 ipynb sha `3394f032…`(H41 받음), Avkir ipynb sha **`af2b6d0aad7b0f15…`**, 92셀 소스 바이트 전부 같음, `metadata.kaggle` 5열쇠 꼴(docker pin · dataSources 없음) | PASS |
| A2 독립 대조: kozy V38(V27 계열 별도 받음)과 V27 모듈 39 중 38 바이트 같음(다른 것 `duel_apply.py` = kozy 고침) | PASS |
| A3 입력 셋 = V27(dataset 13 · model 20 · kernel `estopadilla/ntl-glm-prefix-ab`), 비공개 · T4 · 인터넷 끔 | PASS |
| 판 표류(`logs/dataset_drift.log`): 데이터셋 13개 lastUpdated = H41 기록과 같음(0 표류), estopadilla 현재 run 369866875(V2) = V27 고정 run | PASS |
| R80a 설치: `!pip`/`%pip` 0, pip install 1곳(`gsq_stage.py`, `--target` 자기 디렉터리, `check=True` + capture_output) → 호출부 try/except가 `GSQ SKIPPED: …` 로그(조용히 삼키지 않음); `gsq_stage.py`는 A(V46)와 AST 같음(서식만 다름). 나머지 capture_output 2곳은 `nvidia-smi -L` | PASS |
| R80b %%writefile 39개 몸 바이트(끝 줄바꿈 포함) = V27 → 노트북 안 sha 고정(DIGESTS · PART_HASHES) 그대로, .py 모두 compile | PASS |
| R80c Open Pool: 코드 셀 읽기 0, pool 입력 0 → 판 20 고정 칸 없음(H41 N3 그대로) | PASS |
| E expq.validate 두 요청서 0 오류 | PASS |

- R55 고침(결과 뒤, 코드 일치 탐침에만): 처음 판의 두 점검이 FAIL이었고 둘 다 점검 정의 문제였습니다 — ① `gsq_stage.py` 바이트 비교 → AST 비교(V27 black 꼴 vs V46 한 줄 꼴), ② "open pool" grep에서 마크다운 감사 줄(crtproduction 출처 표기) 뺌. 성능 문턱은 없습니다.
- H41의 FAST_COMMIT 흉내(공개 3행 → 빠른 길 · done 표지 "Public example only. Three placeholders check the file format.")와 R76 35/35는 셀이 같으므로 그대로 씁니다.

## 4. 요청서 (S1이 넣음)

- `analysis_v21/H82_pub737/req/avkir27.json`: kaggle_kernel, `kernel_dir` = `analysis_v21/H41_kirilltym/kernel_Avkir`(슬러그 `blkbeansoymilk/ntl-v21-h41-avkir`, 아직 push 안 됨), hard 0.5h, T4×2, requester = 이 T1 dispatch. H41의 `req/avkir.json`과 같은 커널이므로 **둘 중 하나만** 넣습니다.
- `analysis_v21/H82_pub737/req/submit_avkir27.json`: kaggle_submit, s1_decision, 커널 v1.
- 순서: 커밋 FAST_COMMIT 약 3분(저자 178 s) → COMPLETE 확인 → 제출 1칸(채점 ≤ 9h). R45 · R70은 S1 몫.

## 5. 출처 · 라이선스 · 판

| 것 | 판 · sha | 라이선스 |
|---|---|---|
| kirilltym V27(사본 원본) | run 381952214, ipynb `3394f032e0d6204b6afaf661b11f94a885209cb9bf3490c1fd2b11133c9de960` | Apache 2.0(노트북 본문, H41 make_record); 입력마다 자기 라이선스(H41 `logs/input_licenses.log`) |
| kozykappa V38 | run 382196161, ipynb `72b30138d91df237fbe47ed087ef9a4b95be991605710ca0284ccaba628917e6`(`out/v21/H82/pull/kozy/`) | 본문 "modified Apache 2.0 implementation"; API licenseName 없음 |
| aikhmelnytskyy V28 | run 381950670, ipynb `600f3f037fd580c13234065fded8ad43982e6b3773b89066f6b1dfef0a15ec56`(`out/v21/H82/pull/aikh/`) | 본문 Apache 2.0 표기; API licenseName 없음 |
| kirilltym V31(대조) | run 381967601, ipynb `759537ed…` = H41 `src_v31` 바이트 같음 | 같음 |

## 판정 입력

```
판정 입력: v21-H82 | 요청 둘 사본 0(R64 미충족): kozy V38 채점 중 · 최고 0.730(V13), aikh V28 0.734 · 최고 0.735(V23) — 둘 다 제목 0.737 = 상류 kirilltym 점수 | 실측 0.737 = kirilltym V27(run 381952214), V31 0.728 | 후보 Avkir(H41, ipynb af2b6d0a, V27 셀 바이트 그대로) 다시 점검 PASS(표류 0 · R80 pip 1곳 check=True + GSQ SKIPPED 로그 · pool 0) | 요청서 req/avkir27.json · submit_avkir27.json | 위험: S10 6.7h면 Kimi 건너뜀(H41 장부, 추정) | design a102be2
```

## 삭제함

- 체크포인트 · 캐시 만들지 않음. `out/v21/H82/cj`(익명 쿠키 파일, 수 KB)는 지움. 받은 노트북 3개 · viewmodel json(`out/v21/H82/`)은 출처 기록으로 남김.
