# v21-H4 design: "아이디어" T1 — 우리 쪽 새 카드 찾기 (R72, CPU, 결과 전)

- 날짜: 2026-12-12 23:0x KST. T1 v21-H4 (task task_9e51e28426b7, dispatch ctx_c5c8436e4704). 상위 S1.
- 비교 기준: **v21 = Av734p20**(`ntl-v20-h19-av734p20` v1, ref 59727891, LB 0.734).
- 자원: CPU ≤ 2h(서버 `nice -n 10`), GPU 0, 제출 0, 받기 ≤ 300MB(지금 받을 계획 없음; df 여유 31GB).
- 외부 가중치: 없음(읽기만).

## 읽을 것
1. `EXPERIMENTS.md` LB 민감도(입력 하나만 바꾼 판), S8 28회(`reflection_20261212-2220.md`) 1.3 · 3.7 · 부록.
2. 공개 연구 노트북 `ghazarosbarseghyan91/ntl-0730-queue-ramp`(`out/v21/H2/pull/`, 실행 안 함): 남은 오류 표 · D1 ~ D5 · 절제(ablation) 표 · 판 이력.
3. A 근사 OOF(v20-H7 L24 세 칸 B0 정직 OOF, `analysis_v20/H20_sibclm/judge_h20.py` `load_base` 그대로): 혼동 행렬, 짝별 오류, 가족 안 / 밖 비율, 칸 하나 빠질 때(`MEMBER FAILED` 대리) BA 변화.
4. Av734p20 노트북(`analysis_v20/H19_av734/kernel_Av734p20/`) 셀 9 · 26 · 27 · 29 · 32 · 37과 `infer.py`: 칸별 마감 인자, `MEMBER FAILED` · `GSQ/ATLAS/NATIVE SKIPPED` · V1 `--shrink` 대체 경로, 시간 장부.
5. R73 grep: `analysis_v19/hypotheses_v19.md`, `analysis_v20/hypotheses_v20.md`(있으면), `analysis_v21/hypotheses_v21.md`, `EXPERIMENTS.md`에서 같은 칸 · 같은 길.

## 카드 고르는 기준 (결과 전 고정)
- 넣는 카드: S8 28회 3.7 · R47 · R51 · R65 · R69에 걸리지 않음, R73 grep에서 같은 칸 · 같은 길이 닫힌 기록 없음(있으면 "새 근거" 한 줄 필요).
- 각 카드: 가설 한 줄, 바꾸는 요소 하나, 기대 LB(조건부) · 확률 · E × p(추정 표시), 비용(GPU · CPU · 제출), 실패 기준, R73 줄(grep 결과 + 커밋 해시).
- 순위: E × p 큰 순. E × p < +0.0005인 카드도 표에 남기되 "낮음"으로 적고, GPU 칸을 채우려고 올리지 않음(R72).
- 견고성 카드(마감 여유 · 실패 칸 대체)는 "이미 채점된 판의 비공개 점수는 같은 런에서 나옴"을 따져 LB 값과 보호 값을 따로 적음.
- 결과: `result.md`(카드 표 + E × p 순위 + 첫 카드 한 줄 설계안). 판정 · 띄우기는 S1.
