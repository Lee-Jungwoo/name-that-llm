# v24-H3 design (결과 전): R101 LB 직접 시험 — 손잡이 축 → **R1k-01(kirilltym V54 세 단계)로 바꿈**

T1 v24-H3 (task_a24f48cc8795, dispatch ctx_7688be42c3f5). 처음 카드: S1 12-18 00:0x "R101 한 손잡이". 바꿈: S1 status 12-18 00:0x(msg_6e6c8c444d99) "노브 축 닫고 R1k-01로".
근거: `out/orchestration/spec_v24.md` 덧붙임 1 R101 · `out/orchestration/reflection_20261217-2350.md` 3.1 · `out/orchestration/research/R1_kaggle_public_20261217-2353.md` R1k-01 · R1k-12.

## 0. 기준
- 기준 판 = **den42pin**: `blkbeansoymilk/ntl-v23-h4-den42pin` v1(빌드 `analysis_v23/H4_pinned/make_h4.py`, ipynb sha256 `10eb5a53…0b8` = dennis6886 v42 바이트), 제출 59953643 **LB 0.744**.
- 순위(R102): 공개 LB 0.744 동점 829팀 · 우리 597위. ≥ 0.745는 191팀. 메달 선 은 503 · 동 1,007위. → +0.001이면 약 400위 오름.

## 1. 손잡이 축(처음 할 일 1) — 표만 남기고 **판 0**
den42pin 손잡이 표(CPU, 받은 공개 판 25개 `out/v22/autopilot/*` 셀에서 grep):

| 손잡이 | 자리 | den42pin | 받은 공개 판 25개의 값 | 공개 fork 실측(R1k-12, 웹) |
|---|---|---|---|---|
| ATLAS `WEIGHT` | atlas_rules.py | 0.44 | 0.40(18판) → 0.44(7판: den42 · aik40 · are47 · evg47 · miz21 · kis1 · ban11), 그 밖 없음 | 0.36 / 0.45(csvyyds w045 0.744) / 0.48 / 0.52 모두 ≤ 0.744 |
| ATLAS `MAX_GAP` | atlas_rules.py | 1.75 | 1.75(25/25) | gap 15 / 20 → ≤ 0.744(hhhhhhyc gap15 0.744) |
| ATLAS `CLIP` | atlas_rules.py | 8.0 | 8.0(25/25) | clip 6 → 실측 없음 · ≤ 0.744 |
| sibling 창 `|margin| ≤ 0.35`, 수축 0.55 | sibling_variant.py | 0.35 / 0.55 | 25/25 같음 | family window 0.45 · Claude damp 0.20 → ≤ 0.744 |
| `JOINT_FAMILIES` / `REDUCE_CLAUDE` / `METHOD` | sibling_variant.py | [gemini, claude] / False / paired | 25/25 같음 | — |
| `MIX_FROM` | 첫 셀 | 6 | 6(25/25; banany V4가 10 → 6) | — |
| `GLM_ALPHA` / `CLM_W` | 첫 셀 | 0.55 / 0.60 | 25/25 같음 | q14 w 0.5 · cover 50 · nexact 18 · mb → ≤ 0.744 |

판정(S1 12-18 00:0x): 공개 노브 fork 약 40개가 모두 ≤ 0.744 → **손잡이 판은 내지 않음**(이 카드에서 낸 손잡이 판 0, LB 기록할 것 없음). ATLAS 0.44 → 0.48 / 0.52도 공개 실측 ≤ 0.744로 이미 잼.
(위험 메모: WEIGHT를 올리면 `duel_apply.propose`의 "changes > 0.25 n 또는 > 0.08 N → ATLAS 통째 버림" 가드에 걸려 0.741 근처로 떨어질 수 있음 — 그래서도 닫는 쪽이 맞음.)

## 2. 바꾸는 요소(한 판 = R1k-01 묶음 하나)
kirilltym/glm-kimi-atlas-which-vote-changed-the-score **V54**(본문 "I adapted dennis6886's V42" — den42 위 판, Apache-2.0 표기). 받은 판: `out/v24/H3/pull_kir54/`(ipynb sha256 `6fa16b69…5072`, R1 웹 조사 12-17 23:49 pull, 이번 판 = V54; API 429로 `/54` 고정 재pull은 빌드 전 다시 시도해 sha 맞춤).
V54 대 den42의 모듈 · 셀 diff를 모두 읽음(CPU): 바뀐 것은 아래 ①②③ + **ntl_budget(공유 마감 8h52m, R1k-09)** + Kimi head 정리(kimi_reader 12줄, R1k-09) + 셀 순서 · 설명. **①②③만 옮기고 ntl_budget · Kimi 정리는 옮기지 않음**(den42pin 줄로 되돌림).

| 단계 | V54 코드 | den42pin에 옮기는 자리 | 행 조건 · 한도(코드) |
|---|---|---|---|
| ① '두 답, 한 저자' 이웃 투표 | 새 모듈 `availability.py`(`save_peers` · `final_claims` · `competing_claims` …) + `collision.py`(collision z), `infer.py`의 `save_final_logits`에 `prompt_group` · `collision_deficit` 저장, `duel_apply.check_neighbors` | %%writefile 셀 2개를 `qwen_groups.py` 셀 뒤에 넣음 · `infer.py` 셀 · `duel_apply.py` 셀 · ATLAS 셀(`group_file=FINAL_LOGITS`) | ATLAS 쌍 큐 안의 행만. collision z < 3이면 꺼짐("weak group evidence"). 링크 = 같은 Qwen 그룹 ∧ TF-IDF 겹침 ≥ 0.15. 새 답 자리가 이웃에서 비어 있고 옛 답 자리는 차 있어야 함, 그룹 안 같은 목적지 다툼은 둘 다 버림. **바뀐 행 > N/100이면 0행**, 쌍 한도(0.25 m · 0.08 N) 넘으면 0행. 잘못되면 `peer_error`로 앞 파일 그대로 |
| ② ATLAS 바꿈 문체 거름 | `pngy_residual.Residual.style_evidence`(문체 확률 저장 2줄), `duel_apply.confirm_challenger`, `sibling_variant.choose(return_margin=True)` | `pngy_residual.py` 셀 · `sibling_variant.py` 셀 · `duel_apply.py` 셀 · ATLAS 셀(`style_hint=…`) | sibling 재검토가 바꾸려는 행 중 '1위 → 도전자'로 가는 것은 문체 확률 B > A일 때만. 바꿈을 지우기만 함. 재검토 한도 N/100 그대로 |
| ③ GPT-5.6 합의 취소 | `infer.record_gpt_views`(6판 혼합 · native 순위 npz), CLM 셀 `corroborate_gpt` | `infer.py` 셀 · CLM(tag 0.60) 셀 | tag 모델이 luna / sol / terra 안에서 바꾼 행만, 0.40 재계산 · 두 순위 · 사전이 모두 옛 답 1위면 옛 답 지킴. 바꿈을 지우기만 함(25 % 한도 · 셋째 라벨 금지 그대로). 잘못되면 `view_fallback`로 den42 결과 |

바뀌는 행 수 추정: 셋 다 test에서만 도는 후처리(FAST_COMMIT 커밋 런은 3행 미리보기라 안 돔)라 CPU로 숨은 test 행 수를 셀 수 없음. 코드 한도로 **① ≤ 1 % · ② ≤ sibling 재검토 행(≤ 1 %) · ③ ≤ tag 바꿈 행(≤ 25 % 한도 안, 지우기만)**. 저자 V54 로컬 재생 +0.0022 ~ +0.0029(95 % 구간 > 0, 16/16; 연구 파일 R1k-02). (추정) 합 바뀐 행 ≲ 1.5 %.

외부 가중치: **새것 없음**(입력 35 = den42pin 그대로, 판 고정 그대로). 옮기는 것은 코드뿐: kirilltym V54(Apache-2.0, 노트북 끝 셀), 상류 dennis6886 V42.

## 3. 빌드(R100 고정, make_h4 꼴)
- `make_h3.py`: den42pin ipynb 바이트(sha 확인) → JSON 읽기 → 위 셀 source만 바꾸고 %%writefile 셀 2개 넣기 → `json.dumps(separators=(",",":"), ensure_ascii=False)`(den42pin 바이트 왕복 일치 확인함) → 바뀐 셀 diff를 `logs/cell_diff.log`에.
- 옮기는 법: V54 모듈 · 셀에서 ntl_budget 줄만 den42 줄로 되돌림(`ntl_budget.start` → `subprocess.Popen`, `finish` → `wait() != 0`, `release` → `wait()`, `check()` 줄 지움, `and ntl_budget.remaining() > 0` 지움). 되돌린 뒤 den42 대비 diff가 ①②③ 덩어리뿐인지 스크립트가 assert.
- kernel-metadata: den42pin 것 그대로(`docker_image` 2757e0c7 · `docker_image_pinning_type: original` · 입력 판 고정), id/title/code_file만 `blkbeansoymilk/ntl-v24-h3-r1k01`.
- R80 CPU 점검: 모든 python 셀 ast.parse · 모듈 import(서버 venv) · ①②③ 함수 합성 데이터 smoke(가드: 1 % 넘는 바꿈은 0행, 바꿈 지우기만) · den42pin 대비 안 바뀐 셀 바이트 같음.

## 4. 실행 · 제출 · 판정(R101 그대로)
- push = expq `kaggle_kernel`(이 카드 동시 1개). 커밋 런 > 0.3h면 멈추고 status. COMPLETE · parquet · 이미지 2757e0c7 확인 → expq `kaggle_submit`(메시지 "R101 R1k-01: kirilltym V54 ①②③ on den42pin base"). 제출 직전 `competitions submissions`로 그 UTC 날 우리 제출 수 세어 4 이상이면 다음 UTC 날.
- **판정(결과 전 고정)**:
  - LB ≥ 0.745 → 그 판을 새 바탕(S1에 status), ≥ 0.746이면 바로 status(기준 교체 후보).
  - LB = 0.744 → 다음 판은 ①만(R1k-02), 같은 빌드 꼴.
  - LB ≤ 0.742 → R1k-01 닫음.
  - LB ≤ 0.740 → 빌드 의심, 멈추고 결정 요청(den42pin 0.744에서 지우기 위주 단계 셋으로 −0.004는 코드상 어려움).
  - 0.743 → 잡음 안(R74 ±0.002), 묶음 판정 S1에(기본값: ①만 판 한 번).
- R1 연구 파일의 CPU 재생 P0(471쌍)는 제출 관문이 아님 — 칸이 남을 때 R1k-06용으로만.

## 5. 예산
- Kaggle GPU: 주간 리셋 12-19 09:00 KST. 남은 양(추정) ≈ 4.2h(S8 39회 장부) − v23-H4 커밋 2판(각 약 0.07h, 12-16 15:17 → 15:21) ≈ **4.0h**. 이 카드 커밋 런 판당 ≤ 0.3h · 합 ≤ 1.6h(FAST_COMMIT 약 5분/판이면 8판 ≈ 0.7h). 채점 런은 대회 재실행(우리 주간 쿼터 밖으로 봄 — 추정).
- 제출: ≤ 3 / UTC 날, 합 ≤ 8. UTC 12-17 우리 제출 0(스펙). 서버 CPU ≤ 2h(빌드 · 점검 약 20분). 받기 ≤ 2GB(ipynb 0.5MB).
- 끝: 8판 또는 12-20 09:00 KST.
