# v24-H3 결과 (LB 대기): R101 LB 직접 시험 — R1k-01(kirilltym V54 ①②③ on den42pin)

design 커밋 **5ea3fef**(결과 전). 빌드 커밋 005385a. 손잡이 판 0(S1 12-18 00:0x 노브 축 닫음, design 1).

## 판 표
| 판 | 커널 | 바꾼 것 | ipynb sha256 | 커밋 런 | 제출 id (UTC 날) | LB | 판정 |
|---|---|---|---|---|---|---|---|
| r1k01 | `blkbeansoymilk/ntl-v24-h3-r1k01` v1 | den42pin + V54 ① 이웃 투표 ② 문체 거름 ③ GPT-5.6 합의 (ntl_budget 제외) | 6acec2c231b2… | COMPLETE 5m34s (0.09h), 이미지 2757e0c7 확인(pull -m), 3행 미리보기 | **60016539** (UTC 12-17 1칸째, 그 날 우리 제출 0 → 1) | 대기(채점 ≈ 7.3h → 약 12-18 07:40 KST) | — |
| r1k02 (대기) | `blkbeansoymilk/ntl-v24-h3-r1k02` v1 | den42pin + ① 만 (style_hint 없음 = den42 sibling 재검토, GPT 뷰 없음; infer +4 · sibling +6 −1 · duel_apply +82 −1 · ATLAS 셀 +1, `logs/cell_diff_r1k02.log`, smoke OK) | 1e2327ce7e4e… | COMPLETE 5m27s (0.09h) — UTC 12-17 안에 낼 수 있게 미리 돌림, **제출은 r1k01 = 0.744일 때만** | — | — | — |

## 빌드 · R80 점검 (r1k01)
- `make_h3.py` 로그 `logs/make_h3.log`: den42pin ipynb sha 10eb5a53 확인 · JSON 왕복 바이트 같음 · den42 셀 54개 중 48개 바이트 같음, 바뀐 셀 6개(pngy_residual · infer · CLM · sibling_variant · duel_apply · ATLAS) + 넣은 셀 2개(availability.py · collision.py, V54 그대로). ntl_budget 0줄(assert). python 셀 52개 ast OK. kernel-metadata는 id/title/code_file만 다름(이미지 · pinning original · 입력 판 고정 = den42pin).
- 바꾼 줄 diff: `logs/cell_diff_r1k01.log`(infer +35, pngy +2, sibling +6 −1, duel_apply +82 −1, CLM +37, ATLAS 셀 +2; − 줄은 함수 머리 2줄뿐 — 되돌린 ntl_budget 자리는 den42와 같음).
- 합성 smoke `logs/smoke_r1k01.log`: collision z 진짜 그룹 10.64 / 섞은 그룹 −0.44, `final_claims` 바뀐 행 12 ≤ N/100 24, 약한 그룹 → 0행, 쌍 한도 넘으면 0행, `check_neighbors` 끝까지 12행(큐 안 · 잠금 밖), `confirm_challenger` 바꿈 24 → 13(지우기만), `corroborate_gpt` 뒤집힘 88 중 옛 답 지킴 14(뷰가 옛 답 1위일 때만, 5.5 행 0).
- 커널 출력 모듈(availability · collision · duel_apply · infer)이 빌드 셀과 같음 확인.
- 소스: V54 ipynb sha 6fa16b69…(R1 조사 12-17 23:49 pull, 그때 최신 = V54). `kaggle kernels pull …/54` 고정 재pull sha 6fa16b69… = 빌드 소스와 같음(12-18 00:3x 확인).

## 시간
- Kaggle GPU: 커밋 런 0.09h × 2(이 카드 합 0.18 / 1.6h). 남은 주간(추정) ≈ 3.8h.
- 서버 CPU 약 15분. 받기 < 1MB.
