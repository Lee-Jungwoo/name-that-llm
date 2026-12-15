# v22-H10 결과: banany v2(실측 0.740) = banany V4 + Kimi/ATLAS pair fusion ≠ V51 → R64 v2 셀 바이트 사본 1칸 제출 59895133, 채점 중 (12-15 10:03 KST)

design 커밋 2e2806a(결과 전) · 빌드 커밋 be76ae4.

## 1. 판별 실측 (`web_scores.py` · `web_viewmodel.py`, `logs/web_scores.log` · `logs/web_viewmodel.log`, 익명 웹 API 조회만)
| 판 | 상태 | 실측 |
|---|---|---|
| banany338 small-experiments-explained **V2** "0.738 code + Kimi/ATLAS pair fusion" (sv 382818318) | COMPLETE (23 s) | **0.740**(bestSubmissionScore = V2) |
| V1(취소) · V3 · V4 "n_exact 7" | V3 · V4 COMPLETE | ≤ 0.740(best가 V2) |
| V5 · V6 "kozykappa 0.741 code + explanation"(지금 판 V6, run 382976557) | COMPLETE | V6 제출 59891888 채점 중 |
- 라이선스: API licenseName 없음. 첫 셀 크레딧 kirilltym V27(Apache-2.0) ← evgendvorkin V44; 모듈 머리 Apache-2.0(siddhantrajhans pipeline-code). pair fusion 출처 주석 "kalidenaiarys (Adaptive Prompts V1, 0.738)". 받은 ipynb: v2 sha bad97fd4…, v6 sha e027e55b…(`out/v22/H10/pull/`).

## 2. 계열 · diff (`diff_h10.py` → `logs/diff_h10.log` · `logs/diff_v*_vs_*.diff`)
| 대조 | 결과 |
|---|---|
| 계열 | **V27 계열**: 모듈 39 중 37 바이트 같음, pinned dataSources 35 sourceId == V51 |
| v2 vs kozykappa V51(= H9 59891383) | **다름**: V51의 `sibling_variant.py`(57줄) + `duel_apply` sibling 재선택 블록 없음, 대신 pair fusion. non-writefile 셀은 주석 1줄만 다름 → **중복 아님** |
| v2 vs H8(banany V4 사본) | `duel_apply.py` +30 −0 (`PAIR_FUSION = True`, `fuse_pair`: Kimi 적용 행 중 kimi-/gpt-/glm- 아닌 1·2위 쌍을 logit 차 + PROBE_WEIGHT × Kimi probe 차로 다시 매긴 logits를 `propose` 앞에 씀) · `kimi_apply.py` +5 −2(PAIR_HINT 넘김) · non-writefile +18 −1(주석 + 읽기 전용 요약 셀). 채점 줄 약 35 → R85′ 아님, R64 |
| v6(지금 판) vs V51 | `sibling_variant.py` 2줄(REDUCE_CLAUDE True · gemini만) = kozykappa V55 설정(실측 0.738) → 사본 안 함 |

## 3. 빌드 · 런 · 제출
- `make_h10.py`(`logs/make_h10.log`): kernel_H10 = v2 셀 그대로 + 우리 metadata(입력 35 = H8, metadata.kaggle = H8 5키, 인터넷 끔). R80: 코드 셀 54 == v2(순서 · 바이트), 입력 slug == v2 == V51, pinned sourceId == V51, 파이썬 셀 52 파싱 OK, pip 없음, sibling_variant 없음, PAIR_FUSION · PAIR_HINT 있음. ipynb sha **c32ef1c7…**. R45″ 스크립트 판 `kernel_H10s`(sha 760f405e)는 지어만 둠(노트북이 바로 돎, push 안 함).
- 커밋 런: expq v22_h10_banany2 → blkbeansoymilk/ntl-v22-h10-banany2 v1, **5분 27초 COMPLETE**(완료 줄 "Public example only…", submission.parquet 3행). Kaggle GPU 약 0.09h.
- `watch_h10.sh`(nohup): 10:01:51 COMPLETE → 10:02:11 parquet 3행 확인 → expq submit(요청자 S1) → **제출 59895133**(12-15 01:02 UTC, 12-15 UTC 칸 첫 제출, "4 submissions remaining today"). 없는 R45″ 슬러그 지우기 403은 무해. 로그 `logs/watch.log`.
- 두 변경(V51 sibling + v2 pair fusion) 합친 판은 새 빌드라 짓지 않음(R95‴ · R47) — H9 · H10 LB 뒤 S1 몫.

## LB 문턱(결과 전, design)
≥ 0.739 → R64 두 번 읽기 첫 읽기 통과(기준 교체는 S1, H9와 함께) · 0.738 → 잡음 안, 기준 안 바꿈 · ≤ 0.737 → 무승부, 다시 안 냄.

## 판정 입력
```
판정 입력: v22-H10 | banany338 small-experiments-explained V2 실측 0.740(sv 382818318) = banany V4 + Kimi/ATLAS pair fusion(duel_apply +30, kimi_apply +5 −2), kozykappa V51과 채점 경로 다름(V51 sibling_variant 없음) → 중복 아님 → R64 V2 셀 바이트 사본 kernel_H10 sha c32ef1c7, 커밋 5.5분 COMPLETE, 제출 59895133 (12-15 UTC 칸, 남은 4) | LB 대기
```

## 삭제함
- `out/v22/H10/cj`(익명 쿠키, 4 KB), `out/v22/H10/kernel_out_watch_1`(464 KB, expq 쪽 `out/v22/H10/kernel_out`과 같은 출력). 받은 노트북 `out/v22/H10/pull/`(1 MB)은 출처 기록으로 남김. Kaggle 커널 ntl-v22-h10-banany2는 제출 출처라 남김.
