# v22-H9 결과: v36 = banany V4 중복(사본 안 함) · v40 런 취소 → 채점 경로가 같은 kozykappa V51(실측 0.741) 바이트 사본 → R64 1칸 제출 59891383, 채점 중 (12-15 08:34 KST)

design 커밋 837b9fc(결과 전) · 빌드 커밋 3f226a2.

## 1. 판별 실측 (`web_scores.py` · `web_viewmodel.py`, `logs/web_scores.log` · `logs/web_viewmodel.log`, 익명 웹 API 조회만)
| 판 | 상태 | 실측 |
|---|---|---|
| areebbb v36 "banany338 0.738 V4 replay preflight" (run 382773162) | COMPLETE | **0.738**(bestSubmissionScore V36) |
| areebbb v37 ~ v40("V51 0.741 exact scoring reproduction" · "0.738 base plus V51 paired ATLAS") | **모두 CANCEL_ACKNOWLEDGED** | 없음(앞으로도 v40 판 실측은 안 생김) |
| kozykappa `name-that-llm-5-post-processing-experiments` V51 (run 382762375) | COMPLETE | **0.741**(bestSubmissionScore V51) |
| kozykappa V55(지금 판, REDUCE_CLAUDE True · JOINT_FAMILIES gemini만) | COMPLETE | 0.738(제출 59869453) |
- 라이선스: API licenseName 없음. v40 첫 셀 "V51 … released under Apache 2.0", 계보 banany338 → kirilltym V27(Apache-2.0).

## 2. 계열 · diff (`diff_h9.py` → `logs/diff_h9.log` · `logs/diff_v*_vs_*.diff`, `logs/diff_koz51.log`)
| 대조 | 결과 |
|---|---|
| 계열 | 둘 다 **V27 계열**(모듈 39 중 37 ~ 38 바이트 같음, 입력 35가 banany V4와 sourceId까지 같음). V46 아님 → (c) 해당 없음 |
| v36 vs H8(Avkir + MIX_FROM 6) | 모듈 2개 빈 줄 +1씩, 주석 1줄, `if FAST_COMMIT:` preflight, 읽기 전용 요약 셀 → **채점 재실행에서 달라지는 줄 0 = banany V4와 같은 변경 → (b) 중복, 사본 안 함** |
| v40 vs H8 | 새 모듈 `sibling_variant.py` +58, `duel_apply.py` +31 −3(ATLAS 가까운 쌍 중 gemini · claude 같은 계열 쌍을 프롬프트 짝 공분산 대비로 다시 고름, 바뀐 행 ≤ 1 %일 때만) + FAST_COMMIT preflight. 채점 줄 약 90 → R85′ 아님, R64만 |
| kozykappa V51 vs v40 | 코드 셀 55 = 55, v40 쪽 +90 −0 = 주석 1줄 + `if FAST_COMMIT:` 블록뿐 → **채점 경로 바이트 같음** |

## 3. 판단 · 빌드 · 런
- (a) R64 문턱 ≥ 0.739 "그 판 버전의 실측": v40은 실측이 없고 앞으로도 없음. 채점 경로가 같은 **V51 판 실측 0.741**으로 R64 카드 → V51 셀 바이트 사본(design에 결과 전 기록).
- `make_h9.py`(`logs/make_h9.log`): kernel_H9 = V51 셀 그대로 + 우리 metadata(입력 35 = H8, metadata.kaggle = H8 5키, 인터넷 끔). R80: 코드 셀 55 == V51(순서 · 바이트), 입력 == V51 == v40, 파이썬 셀 53 파싱 OK, pip 없음, ipynb sha **efc9e983…**. R45″ 스크립트 판 `kernel_H9s`(sha 445857f0)는 지어만 둠(노트북이 바로 RUNNING이라 push 안 함).
- 커밋 런: expq v22_h9_koz51 → blkbeansoymilk/ntl-v22-h9-koz51 v1, 08:28 RUNNING, **5분 27초 COMPLETE**(완료 줄 "Public example only…", submission.parquet 3행).
- `watch_h9.sh`(nohup, pid 4001304): 08:33:46 COMPLETE 확인 → expq submit(요청자 S1) → **제출 59891383**(12-14 23:33 UTC 칸, "1 submissions remaining today"). 없는 R45″ 슬러그 지우기 시도의 "access" 오류는 무해. 로그 `logs/watch.log`.

## LB 문턱(결과 전, design)
≥ 0.739 → R64 두 번 읽기 첫 읽기 통과(기준 교체는 S1) · 0.738 → 잡음 안, 기준 안 바꿈 · ≤ 0.737 → 무승부, 다시 안 냄.

## 판정 입력
```
판정 입력: v22-H9 | areebbb v36 실측 0.738 = banany V4 채점 경로(채점 줄 diff 0) → 중복, 사본 안 함 | v40 런 CANCEL(실측 없음), 채점 경로 = kozykappa V51(실측 0.741, run 382762375; v40 − V51 = 주석 + FAST_COMMIT 블록뿐) → R64 V51 셀 바이트 사본 kernel_H9 sha efc9e983, 커밋 5.5분 COMPLETE, 제출 59891383 | LB 대기
```

## 삭제함
- `out/v22/H9/cj`(익명 쿠키), `out/v22/H9/kernel_out_watch_1`(468 KB, expq 쪽 `out/v22/H9/kernel_out`과 같은 출력). 받은 노트북 `out/v22/H9/pull/`(2.6 MB)은 출처 기록으로 남김. Kaggle 커널 ntl-v22-h9-koz51은 제출 출처라 남김.

- (S1 12-15 12:5x, S7 44회) joey1d/ntl-auto-fork-0-741-dual-family · bigbag1983/ntl-0741-fork = kozykappa V51 fork로 보임 — 실측 안 함, 사본 안 함(59891383이 같은 채점 경로).

- (S1 12-15 13:5x) mzishran gemini-close-calls · ctogaurav ntl-kozy741-exact9 · kalidenaiarys dual-family-prompt-matching = 첫 셀 0.741, V51 fork로 보임 — 실측 안 함(mzishran은 감시 목록에 더해 R98이 실측으로 봄).

- (S1 12-15 15:2x) dushiqi2026 ntl-0-741-fork · alaricer ntl-fork-h1 · huanansu ntl-ban738 = V51/banany fork로 보임 — 실측 안 함. ye070301 ntl-w20-kozy741: 첫 셀이 "kozykappa Dual-Family Prompt Matching(0.741) fork, 71셀 원본 그대로 + 설명 셀"이라고 스스로 적음, "0.750"은 주장 아님(그 저자 최고 0.732) → V51 fork, 실측 안 함, 감시 목록 안 더함. w19 = kirilltym 0.738 fork.
