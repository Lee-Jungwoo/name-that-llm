# v22-H8 결과(중간): banany338 V4 = Avkir + MIX_FROM 6 한 줄 확인 → 사본 빌드 · push, **두 판 모두 Kaggle QUEUED** → 서버 감시 watch_h8.sh가 COMPLETE 뒤 자동 제출 (12-15 04:5x KST)

## 1. 판별 실측 (`web_viewmodel.py` · `web_scores.py`, 로그 `logs/web_viewmodel.log` · `logs/web_scores.log`, 익명 웹 API 조회만)
| 항목 | 값 |
|---|---|
| 커널 | banany338/name-that-llm-0-738-explained-readers-glm-kimi, currentVersionNumber **4**, currentRunId 382548601(표시) |
| V4 | "V3: 0.737 + MIX_FROM 6 (exact mix from 6 texts)", 12-14 03:32 UTC, COMPLETE |
| 연결 제출 | 59844542, sourceScriptVersionId **382538994**, scoreFormatted **0.738** (= bestSubmissionScore, kernelVersionNumber 4) |
| 뒤 판 | V5 · V6 · V8 · V9 취소, V7(CLM_W 0.70) COMPLETE · 점수 없음 |
| 라이선스 | API licenseName 없음. 노트북 상류 kirilltym V27 = Apache-2.0(Avkir make_record), 입력 35 각자 라이선스 |

## 2. diff (`diff_h8.py`, `logs/diff_h8.log`, `logs/diff_banany4_vs_Avkir.diff`)
- 주의: 판 번호 없는 `kaggle kernels pull`은 V9 초안(V4 + `n_exact=7`, 취소됨, sha 4acab5d1…)을 줌. **`…/4`로 받은 V4(sha 09bc1202…)를 씀.**
| 대조 | 결과 |
|---|---|
| V4 vs Avkir %%writefile 모듈 | **39/39 같음** |
| 그 밖 코드 | `MIX_FROM = 10` → `MIX_FROM = 6  # [ours, V3] …` **채점 줄 1개** + 읽기 전용 요약 셀 1개(+17, 제출 파일 안 바꿈) |
| 입력 | dataset 13 · model 20 · kernel 1 · comp = Avkir와 같음(notebook dataSources 35) |
| 고른 길 | Avkir + 그 1줄(diff 더 작음). kernel_H8 ipynb sha **c76ff864…**, Avkir와 ipynb 줄 diff 1(셀 source 1개), 파이썬 셀 51개 파싱 OK(R80, 상수만 바꾼 판이라 R88 예외) |

## 3. 커밋 런
| 판 | 슬러그 | push(KST) | expq 작업 | 상태(04:53) |
|---|---|---|---|---|
| 노트북 T4×2 | blkbeansoymilk/ntl-v22-h8-banany4 v1 | 04:26 | v22_h8_banany4 | **QUEUED 27분** |
| 스크립트(R45″, 같은 셀 53개 바이트를 순서대로 실행, sha 9ecdd33b) | blkbeansoymilk/ntl-v22-h8-banany4s v1 | 04:36 | v22_h8_banany4s | **QUEUED 17분** |
- 우리 다른 커널은 RUNNING · QUEUED 없음(목록 확인). H7 때 바로 돌던 스크립트 커널도 이번엔 QUEUED.
- expq timeout 0.5h는 QUEUED를 포함하므로 expq 작업은 곧 timeout 실패로 뜰 것(커널은 Kaggle에 그대로 남음, expq는 지우지 않음).
- **서버 감시 `watch_h8.sh`(nohup, pid 3890054, 5분마다, 12h 상한 16:53 KST)**: 먼저 COMPLETE인 판의 출력 받기 → submission.parquet 확인 → 다른 판 지움 → `req/submit_banany4_auto.json`(그 슬러그, s1_decision true, 요청자 S1) expq submit → Orca status. 둘 다 ERROR/CANCEL이거나 12h 넘으면 둘 다 지우고 제출 안 함. 로그 `out/v22/H8/watch.log`, 끝 표시 `out/v22/H8/watch_end.txt`.
- 제출 메시지: 'R85 rank slot, byte copy of banany338 V4 (kirilltym V27 + MIX_FROM 6), Apache-2.0 upstream, our metadata only'. 09:00 KST 전에 COMPLETE면 12-14 UTC 남은 칸으로 들어감.

## LB 문턱(결과 전, design)
≥ 0.739 → R64 두 번 읽기 후보 · 0.738 → 순위용 그대로(v22 기준 안 바꿈) · ≤ 0.737 → 무승부(타이밍 흔들림, 다시 안 냄).

## 판정 입력
```
판정 입력: v22-H8 | banany338 V4 실측 0.738(제출 59844542, run 382538994) = Avkir + MIX_FROM 6 한 줄(모듈 39/39 같음, 입력 35 같음) | 사본 kernel_H8 sha c76ff864 push, 노트북 · 스크립트 두 판 QUEUED → watch_h8.sh가 COMPLETE 뒤 자동 제출(R85′ 1칸) | LB 대기
```

## 삭제함
- 아직 없음(감시가 남은 판을 지움). `out/v22/H8/cj`(익명 쿠키) 지움. 받은 노트북(`out/v22/H8/pull/`, 약 1.5 MB)은 출처 기록으로 남김.
