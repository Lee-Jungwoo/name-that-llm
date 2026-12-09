# v19-H9 design: Av22c = Av20c에서 Open Pool만 판 22로 (결과 전 커밋)

- 날짜: 2026-12-10 03:0x KST. 워커 dispatch ctx_425d479de832, task task_88705cf9f7ac. 상위 S1 ctx_e33261833b1a.
- **가설 한 줄**: Av20c(LB 0.729)의 Open Pool을 Kaggle 판 20(245,586행)에서 판 22(348,023행, 12-08 04:44 UTC 갱신)로 바꾸면 LB가 달라진다(방향 모름). v19-H3 design의 남은 질문 "판 20 vs 판 22".
- **바꾸는 요소 하나**: Open Pool 판. 나머지 노트북 바이트는 Av20c와 같음(`make_av22c.py` diff 점검 PASS, `logs/make_av22c.log`).
  - (가) `kernel-metadata.json` dataset_sources 같은 칸: `blkbeansoymilk/ntl-open-pool-v20` → `crtproduction/name-that-llm-open-pool`(판 없음 = 판 22). 그에 맞춰 make_v20이 바꿨던 장착 점검 `_SLUGS` 줄(셀 2·5·6)의 이름을 `ntl-open-pool-v20` → `name-that-llm-open-pool`로 되돌림(안 되돌리면 장착 점검이 실패) — kernel_A와 같은 이름.
  - (나) assert 셀(7): 행 수 245,586 → 348,023, 파일 하나 + 경로에 `name-that-llm-open-pool`. 가짜 입력 selftest S1~S4 PASS.
  - (다) 메타 id/title/code_file = `ntl-v19-h9-av22c`. docker_image 없음, 입력 47개(≤ 50). GLM 장착 이름은 Av20c에서 고쳐진 그대로.
- 판 22 확인(03:0x KST, kaggle CLI): `crtproduction/name-that-llm-open-pool` lastUpdated 2026-12-08 04:44:17 UTC, size 156,211,302, `ntl_open_pool.parquet` 169,394,683 바이트(12-08 04:44:24) — H3가 적은 판 22와 같은 갱신 시각.
- **외부 자료**: `crtproduction/name-that-llm-open-pool` 판 22(올린 사람 crtproduction, CC BY-SA 4.0, 348,023행). 그 밖의 입력은 Av20c와 같음. 외부 가중치 추가 없음.
- **데이터·예산**: GPU 0(커밋은 FAST_COMMIT 짧은 경로, 약 5분), 제출 채점 런은 Kaggle 쪽 GPU(Av20c와 같은 시간). 쿼터 ≤ 0.3h.
- **비교 대상(R18 판정 시점 기준 구성)**: Av20c `59590262` LB **0.729**(v20 기준, spec_v20.md). 같은 노트북·같은 입력, pool 판만 다름.
- **기대**: Δ(Av22c − Av20c) −0.003 ~ +0.005 (추정: pool은 SVC·extra draw에만 쓰이고 draw 수는 matched_counts로 묶임; 판 22는 행이 42% 많아 draw 표본이 바뀜). A(판 22, 커밋만) LB는 없음 — A′ 0.725는 pack 위라 직접 대조 아님.
- **판정 띠(LB, 결과 전)**:
  - Δ ≥ **+0.005** → 채택 후보, 이후 판 22를 기본 pool로.
  - Δ ≤ **−0.004** → 판 20 고정 확정.
  - 그 사이 → 기록만(잡음 안, 판 20 유지).
- R43 시간 장부: 칸을 더하지 않음(같은 노트북, pool 행 수만 늘어 SVC prefit·draw CPU 시간이 조금 늚(추정 수 분)). V1 덮개는 Av20c와 같음.
- 실행: expq `kaggle_kernel` 커밋(`req/commit_Av22c.json`, job `v19_h9_av22c_commit`, 요청자 dispatch ctx_425d479de832). QUEUED 30분이면 같은 바이트 새 슬러그 `ntl-v19-h9-av22c-r2`를 나란히, 먼저 도는 쪽만 남김. DONE이면 S1에 status 한 줄. 제출은 S1(마감 08:30 KST, 12-09 UTC 남은 2회가 09:00 KST에 사라짐).
