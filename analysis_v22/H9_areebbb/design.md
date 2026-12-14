# v22-H9 areebbb fingerprint v36 · v40: 계열 · 사본 판단 (설계, 결과 전 — 커널 런 · LB 전)

- 가설 한 줄: areebbb `0-737-every-model-leaves-a-fingerprint` v40이 주장하는 0.741(= kozykappa V51 실측)의 채점 경로를 바이트 사본으로 내면 우리 LB가 기준 Avkir 0.737보다 R64 문턱(+0.002)만큼 위.
- v22 기준 구성(R18): Avkir(kirilltym V27 바이트 사본, ipynb af2b6d0a, LB 0.737). 오늘 이미 H8(Avkir + MIX_FROM 6 = banany338 V4, 제출 59887986, 채점 중).

## 받은 것 (`kaggle kernels pull -m …/36 · /40`, 조회만) · 판별 실측 (`web_scores.py` · `web_viewmodel.py`, 익명 웹 API 조회만)
| 판 | sha256(ipynb) | 판 이름 · 상태 | 실측 |
|---|---|---|---|
| areebbb v36 | 1157e73b… | "V36 \| banany338 0.738 V4 replay preflight", COMPLETE, run 382773162 | **0.738**(= bestSubmissionScore, V36) |
| areebbb v40(지금 pull 기본 판과 같은 바이트) | 75c9f38b… | "V40 0.738 base plus V51 paired ATLAS", **CANCEL_ACKNOWLEDGED**(V37~V40 모두 취소) | **없음 — 런이 취소되어 앞으로도 v40 판 실측은 나오지 않음** |
| kozykappa `name-that-llm-5-post-processing-experiments` V51(v40 첫 셀이 인용한 출처) | de71a0ef… | run/scriptVersionId 382762375, COMPLETE | **0.741**(= bestSubmissionScore V51). 지금 판 V55(REDUCE_CLAUDE · gemini만) 실측 0.738 |

## 계열 · diff (`diff_h9.py` → `logs/diff_h9.log`, `logs/diff_koz51.log`)
- 둘 다 **V27 계열**(%%writefile 모듈 39개 중 37~38개가 Avkir · banany V4와 바이트 같음, 입력 35 = banany V4와 sourceId까지 같음). V46 계열 아님 → (c) 해당 없음.
- **v36 vs H8(Avkir + MIX_FROM 6)**: 모듈 2개에 빈 줄 1개씩, 주석 1줄, `if FAST_COMMIT:` 안의 입력 점검(preflight) 블록, banany의 읽기 전용 요약 셀. **채점 재실행(rerun)에서 달라지는 줄 0** → banany V4와 같은 변경(MIX_FROM 6) → **(b) R85′ 칸 중복, 사본 안 함.**
- **v40 vs H8**: 새 모듈 `sibling_variant.py`(+58) + `duel_apply.py` 훅(+31 −3, ATLAS 가까운 쌍에서 gemini · claude 같은 계열 쌍을 프롬프트 짝 공분산 대비로 다시 고르고, 바뀐 행 ≤ 1 %일 때만 적용) + FAST_COMMIT preflight(V51 규칙 재연, 채점 아님). 채점 줄 약 90 → R85′(≤ 2줄) 해당 없음, R64만.
- **kozykappa V51 vs v40**: 코드 셀 55 = 55, v40 쪽 +90 −0 = 주석 1줄 + `if FAST_COMMIT:` 블록뿐. **채점 경로는 바이트 같음.** 그래서 v40의 "0.741"은 V51 판 실측이 뒷받침함.

## 판단(결과 전 규칙 적용)
- (a) 문턱 ≥ 0.739는 "그 판 버전의 실측 LB"(spec_v22 R64). v40 판은 취소되어 실측이 생기지 않음. **채점 경로가 바이트 같은 kozykappa V51 판의 실측 0.741 ≥ 0.739 → R64 카드는 V51 판 사본으로 지음**(v40보다 diff가 작고, 실측이 붙은 그 판 자체). 이 대체는 결과 전(우리 커널 런 · LB 전)에 적음.
- (b) v36 = banany V4 같은 변경 → 사본 안 함.
- (c) 해당 없음(V27 계열).

## 빌드 (`make_h9.py`)
- kernel_H9 = kozykappa V51 ipynb(de71a0ef…)의 셀 그대로 + 우리 metadata(H8과 같은 kernel-metadata.json 입력 35, `metadata.kaggle` = H8의 5키: T4, 인터넷 끔, GPU 켬). V51 원본 metadata의 isInternetEnabled true는 끔(채점 재실행은 어차피 인터넷 끔, 코드에 pip 없음).
- R80 점검: 코드 셀 목록이 V51과 같음(순서 · 바이트), 입력 == V51 · v40(같은 sourceId 35), 파이썬 셀 파싱, 채점 경로가 v40과 같음(v40 − FAST_COMMIT 블록 − 주석).
- 외부 가중치: Avkir · H8과 같은 입력 35(각자 라이선스). 노트북: kozykappa V51(Apache-2.0을 이은 banany338 → kirilltym V27 계보, v40 첫 셀에 "released under Apache 2.0"이라고 적혀 있음; API licenseName 없음).

## 예산 · 실행
- Kaggle GPU: FAST_COMMIT 커밋 하나(약 3분, hard 0.5h), 노트북 T4×2. QUEUED 10분이면 R45″ 스크립트 판(H8 꼴). 서버 CPU 수 분. 받기 < 5 MB.
- 감시 `watch_h9.sh`(nohup, Claude 없이, 5분 폴, 12h 상한): 먼저 COMPLETE인 판 출력 → submission.parquet 확인 → 다른 판 지움 → expq submit(R64 1칸, 요청자 S1) → Orca status. 둘 다 ERROR/CANCEL이거나 12h 넘으면 지우고 "사본 안 냄" 기록.
- 제출 ≤ 1(R64 조건: V51 판 실측 0.741 ≥ 0.739).

## LB 문턱(결과 전)
- ≥ 0.739 → R64 두 번 읽기 첫 읽기 통과(기준 교체는 S1 · 두 번 읽기 평균 > 0.737로).
- 0.738 → 잡음 안(V51 0.741이 위로 흔들린 값일 수 있음, V55 0.738 참고), 기준 안 바꿈.
- ≤ 0.737 → 무승부 · 다시 안 냄.
