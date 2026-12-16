# v24-H2 결과: 0.744 공개 판 단계 표 · 합친 판 E×p → **닫음** (빌드 0, push 0, 제출 0)

design 커밋 0ed201e(결과 전). 코드 `extract.py`(ipynb → %%writefile 모듈 · 나머지 셀 추출, 모듈 sha 표), 로그 `logs/module_table.log` · `logs/step_diffs.log` · `logs/aik_part3_head.txt`.

## 0. 공개 커널 출력
이 대회 커밋 런의 보이는 test는 3행(우리 런 submission.parquet (3, 2)) → 숨은 test의 바뀐 행을 공개 출력으로 셀 수 없음. 받기 0 B. 바뀐 행 조건은 코드에서 읽음(추정 표기).

## 1. 공통 바탕
- banany338 small-exp **V7(0.743) ≡ lightningv08 v65(0.743)**: %%writefile 35개 전부 바이트 같고 나머지 셀 diff 0줄 → 바탕 = ban7.
- kalidenaiarys v5(0.743)는 다른 계열(ban7과 모듈 20/40 같음). kishor1123 v1만 이 계열 위.
- 0.744 판의 ban7 대비 같은 모듈 수: den42 34/35 · aik40 34/38 · evg47 34/35 · are47 34/35 · miz21 34/35 · ban11 34/35(kis1은 kal5 대비 33/41).

## 2. 단계 표
| 단계 | 무엇을 바꾸나 | 행 조건(코드) | 든 판 · 공개 실측 Δ(바로 앞 판 → 이 판) | den42 |
|---|---|---|---|---|
| **S1 ATLAS 0.44** | `atlas_rules.py` `WEIGHT = 0.40 → 0.44`(한 줄) | ATLAS 쌍 큐(top-2 gap < MAX_GAP 1.75 · 현재 답 = top1 · 보호 아님 · glm/gpt(/kimi) 아님) 중 0.40·δ ≤ gap < 0.44·δ인 행이 더 바뀜 | ban11(ban7 0.743 → 0.744), evg46 → 47(0.743 → 0.744), are46 → 47(0.743 → 0.744), miz20 → 21(0.743 → 0.744), kal5 → kis1(0.743 → 0.744), aik38 → 40(0.744 → 0.744, S2 위) | **있음** |
| S1′ (kis1 재표현) | `handoff14.py`: pair fusion = den42 `fuse_pair`와 같은 행 · 같은 값(검증 추가), `guarded_weight`: 0.44가 상한(0.25 n · 0.08 N)을 넘으면 ATLAS 전체를 버리는 대신 0.40으로 | 상한을 넘는 test에서만 다름 — den42가 0.744를 냈으므로 넘지 않았다고 봄(추정) | kis1 | S1로 묶음, E 0 |
| (속도 · 안정) | kis1 gauss/prompt_dp group_cache, duel_worker OOM 반 나누기 | 행 안 바뀜(같은 값 캐시, OOM에서만 동작) | kis1 | 단계 아님 |
| **S2 aik 동점 깨기 + house-first** | 셀 part 1 ~ 3 + `cl1_load.py` · `cl5_infer_worker.py` · `cl6_worker.py`(저자 학습 LoRA24 OLMo-2-7B/Gemma-3-4B/Llama-3.2-3B × 5 fold + cl5 4모델, 입력 `aikhmelnytskyy/name-that-llm-merged-part-01/02`), ATLAS 뒤 30분 | (a) house-first: 보호 아님(V1 GLM/sel 마스크 + **style 단계 뒤 Kimi · class-LM · ATLAS가 바꾼 행**) · 답 = 스택 argmax · 답의 house ≠ 질량 최대 house → 그 house 최고 클래스. (b) 동점 깨기: 같은 계열(claude/gpt/gemini) top-2 · log-prob gap < 0.2 · 저자 모델 argmax = 2위 · p ≥ 0.7 | aik38(ban7 0.743 → **0.744**, ATLAS 0.40 그대로) | **없음** |
| 단계 아님 | den42 · are47: proof 셀(variant 태그 · campaign-proof json), are47 끝 줄바꿈, miz21 print, evg 46/47 EDA 셀(submission 안 씀) | — | — | — |
| kal5 계열 차이 | kal5 대 ban7 모듈 15개(clm_member · duel_apply · sibling_variant …) | — | 두 바탕 모두 0.743 → Δ 0 | E 0 |

요지: 0.744 판 7개 중 6개(den42 · evg47 · are47 · miz21 · ban11 · kis1)는 **같은 단계 S1 하나**(ATLAS 0.40 → 0.44; 0.743 → 0.744가 서로 다른 저자 5번 재현). den42와 다른 단계는 **S2 하나**(aikhmelnytskyy)뿐.

## 3. S2 겹침 · E×p
- o(S2) ≈ 0(추정, 코드): S2는 style 단계 뒤 ATLAS가 바꾼 행을 `_prot |= _later`로 보호 → S1이 바꾼 행은 S2가 건드리지 않음. (a)(b)는 답 = 스택 argmax인 행만 → ATLAS 교체 행과 거의 서로 남.
- Δ_pub(S2) = +0.001(aik38 0.744 − ban7 0.743, 3자리, 참값 구간 0 ~ +0.002).
- **주 E×p(S2 on den42) = 0.001 × (1 − 0) × 1/5 = +0.0002 < +0.001 → R84 바닥 아래.**
- 민감도: R96′꼴 × 0.5 → +0.0005, Δ 위 끝(0.002) × 1/5 → +0.0004, Δ 위 끝 × 0.5 → +0.001(구석 하나만 닿음).
- **합친 판은 이미 보드에서 재졌음**: aik40 = ban7 + S1 + S2. 모듈로 den42 + cl 모듈 3개 + S2 셀(den42와 모듈 35/35 같음, diff는 cl 모듈 · 셀뿐, `logs/step_diffs.log` 끝) → 공개 실측 **0.744 = den42 0.744**. 합친 판 Δ 점값 0(구간 −0.001 ~ +0.001). R96″(이미 잰 몫)로 E = 0. aik40 바이트 사본은 autopilot 길(0.744 < 문턱 0.745)이라 카드 아님.

## 4. 판정 제안
**닫음** — den42와 겹치지 않는 0.744 단계는 S2 하나이고 주 E×p = +0.0002 < +0.001(R84). 그 합친 판(aik40 = den42 + S2)은 이미 공개 실측 0.744로 den42와 같음. 빌드 · R80 점검 · 요청서 없음(`req/` 비어 있음). 0.744 판들이 0.743 바탕 위 단계 하나씩(+0.001)이라 design 3에 미리 적은 대로 구조상 빌드 조건(Δ_pub ≥ +0.005)을 채우는 단계가 없었음.
- 다음에 다시 볼 때: 공개 판이 ban7/den42 계열에 +0.002 이상 단계를 얹어 실측 ≥ 0.746이 나오면 autopilot(R98′)이 먼저 잡음.

## 시간 · 삭제
- 서버 CPU 약 25분(1코어, 받기 0 B, Kaggle 0, 제출 0).
- 삭제함: `analysis_v24/H2_merge744/mods/`(추출한 모듈 사본 16판, 7.4 MB — `extract.py`로 다시 만들 수 있음).
