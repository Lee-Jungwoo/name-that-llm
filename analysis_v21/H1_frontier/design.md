# v21-H1 design: 공개 프런티어 검증 · zangty OOF 멤버 · 0.74 위 조사 (판정 문턱만, 결과 전 커밋)

- 날짜: 2026-12-12 19:0x KST. T1 v21-H1 (task task_d7492a321d8e, dispatch ctx_b62a382a3311). 상위 S1 ctx_e33261833b1a.
- 근거: `out/orchestration/reflection_20261212-1620.md` 1.2 · 3.3 ③ (S8 반성 27회), `out/orchestration/spec_v21.md`.
- 비교 기준 줄(R18): **v21 = Av734p20(`ntl-v20-h19-av734p20` v1, ref 59727891, LB 0.734)**.
- 자원: CPU · 조회만(서버 직접, 각 1코어 · 5분 안 · 1GB 아래). GPU 0, 제출 0, 받기 합 ≤ 1GB(받기 한 건 ≤ 100MB, 받기 전 `df` 확인). 받은 노트북은 실행하지 않습니다.
- 외부 가중치: 없음(조회만; 쓰는 외부 자료는 result.md에 slug · 올린 이 · 라이선스 · 판).

## (a) IceFire v4 검증 (R64)

- 대상: romanrozen `icefire-v4-ember-glm-0-55-class-lm-0-6`(scriptVersionId 381471032), `icefire-v4-gpt-sibling-reader-0-6`(381472358).
- "확인된 best LB" = Kaggle 커널 페이지 · 리더보드 표기(API의 `bestPublicScore` 등 또는 web-fetch)로 본 공개 점수. 노트북 셀 안 주장 · 남의 인용(dennis6886)만이면 "미확인"입니다.
- **문턱(결과 전 고정)**: 확인된 best LB **≥ 0.736**(= v21 0.734 + 0.002)
  - 넘음 → design 덧붙임에 pool 판 20 고정 사본 빌드안(`analysis_v20/H19_av734/make_av734.py` 재사용)을 적고 S1에 결정 요청(기본값: 빌드는 T1, 제출은 S1).
  - 0.736 아래 또는 미확인 → "같은 계열(V46/V51 + 무게 차이)" 한 줄로 닫음. 사본을 짓지 않습니다. 무게만 바꾼 판은 R69로 쓰지 않습니다.
- 셀 diff · 입력(dataset/model/kernel sources) diff 표: V46(`analysis_v20/H19_av734/src/`) · V51(`analysis_v20/H21_av734b/src/`) 대비.

## (b) zangty `ntl-oof-members-q8v5` · `q14v5`

- `kernels pull -m`(코드 · 메타)와 `kernels output` 파일 목록(이름 · 크기 먼저). 받기는 한 파일 100MB 아래만.
- **"A(v21) 멤버의 정직 OOF" 판정 조건(결과 전 고정)**, 넷 다 맞아야 "예":
  1. 멤버가 V46/V51 노트북이 실제로 쓰는 q8v5 / q14v5 어댑터(같은 dataset slug · 같은 fold 어댑터)를 씀.
  2. 각 행 로짓이 그 행을 학습에 쓰지 않은 fold 어댑터에서 나옴(fold 분할이 어댑터 학습 분할과 같음; 확인 수단 = 코드의 분할 규칙 또는 fold id 열).
  3. 행 수가 공식 train 전체(또는 fold 전체 합)이고 id로 우리 train과 맞출 수 있음.
  4. 라벨 순서를 알 수 있음(A LABELS ≠ ntl_eval 순서, v20-H7 기록) — 순서표를 result.md에 적음.
- "예"면 result.md에 "A 스택 근사 OOF 재구성" 카드 초안(입력 · 서버 CPU 시간 · 판정에 쓰는 법). "아니오/부분"이면 어느 조건이 빠졌는지 한 줄.

## (c) 0.74 위 조사 (R66)

- `competitions leaderboard name-that-llm --download` CSV로 ≥ 0.740 · ≥ 0.760 팀 수를 26회(12-12 07:17 UTC: 95 · 53) · H6(12-10 22시: 88 · 50)와 비교.
- 그 팀(또는 팀원) 이름으로 공개 노트북 · 데이터셋 · 토론 글 검색(Kaggle API + web).
- **닫는 조건(결과 전 고정)**: 12-10 00:00 UTC 뒤 그 팀들이 올린 공개 노트북 · 데이터셋 중 **점수 ≥ 0.740을 주장하거나 A에 없는 새 reader 가중치를 담은 것이 0건**이면 "0.74 위 길은 공개에 없음"으로 닫음. 1건 이상이면 목록과 다음 카드 후보를 적음.

## 보고

worker_done(자기 dispatch): (a) best LB · 문턱 판정, (b) zangty 출력 정체 + 카드 초안 유무, (c) 0.74 위 한 줄, 커밋 해시.
