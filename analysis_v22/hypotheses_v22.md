# v22 가설 목록

기준: **v22 = Avkir** — 공개 kirilltym V27(공개 LB 실측 0.737, Apache-2.0) 바이트 사본, 커널 `blkbeansoymilk/ntl-v21-h41-avkir` v1, 제출 59807275 **LB 0.737**(12-14 04:4x). 규칙: `out/orchestration/spec_v22.md`(= spec_v21 이어받음 + 기준 절). v21 표는 `analysis_v21/hypotheses_v21.md`(닫힌 길 grep, R73).
- 판정: paired SD = √(f/1600), R74 잡음 문턱 0.002. 공개 사본 카드(R64) ≥ 0.739(그 판 버전 실측). Avkir 위 단계는 R94(하나씩) · R88(리허설) 뒤 LB로.
- 우리 노드에서 Avkir: Kimi 문 닫힘 · ATLAS 9.8 % · V1 INT4 + Flash 33 %(v21-H84).

## GPU 줄

| 줄 | 진행 | 대기 |
|---|---|---|
| Kaggle GPU (할당량 약 8h 남음) | 지금 빔. **Avkir 59807275 LB 0.737 → v22 기준.** 12-14 09:02 KST Av734q38b2 자동 제출 예약(Avkir 위 q38r 관문) | 12-14 UTC 5칸 |
| Kaggle TPU (20h/주, 이번 주 안 씀) | 이번 주 v5e-8 · v6e-8 모두 QUEUED만(Kaggle 쪽 자리 없음). 다음 probe 12-14 09:00 | — |
| WSL 3060 (PC) | 12-13: H55 · H57 · H59 · H65 · H66 · H67 · H69 · H68 · H77 · H81(모두 FAIL · 묶음) → **H85 Gemma-2-9B L26 NF4 LoRA 정직 5 fold 밤샘 23:57 ~ 12-14 오전**(WSL GPU mapping 오류 → max_len 256). PC 27B 베이스 지움, df 64 % | — |
| Colab 무료 T4 (무료만, 1h 단위) | 12-13 11:35 ~ 12-14 04:10 'Service Unavailable' 40번 → **04:40 세션 받음 → 맞는 카드 없음(H85 fp16 · H88 E×p < +0.0003)으로 놓음**, 30분 다시 시도로 | — |
| 서버 CPU · PC CPU | 빔 | — |

### 결정 나무 — 12-14 칸 (S8 33회 · R92, **결과 전 고정 12-14 04:3x**)

| Avkir 59807275 결과 | 09:02 q38b2 예약 | 그다음 칸 |
|---|---|---|
| 아직 안 옴 | 그대로 냄(A 위 q38r 첫 LB 측정) | Avkir 결과 뒤 아래 줄 |
| ≥ 0.737(R91 동점 ≥ 20팀이면 두 번째 읽기 없이) | **뜻이 바뀜** — 그대로 내되 'Avkir 위 q38r 관문'(q38b2 ≥ 0.736이면 Avkir + q38r 판 R88 뒤, ≤ 0.735면 큰 판독기 얹기 Avkir 위에서도 안 함) | v22 = Avkir(H87 닫힘 → 'Avkir + Kimi' 칸 없음) |
| 0.736 | 그대로 냄(관문 뜻) | Avkir 두 번째 읽기(R91 미충족이면) |
| 0.734 ~ 0.735 | 그대로 냄 | q38b2 결과 뒤 다음 칸(H87 닫힘) |
| ≤ 0.733 | 그대로 냄 | Avkir 계열은 우리 노드에서 재현 안 됨으로 기록(H87 닫힘, Kimi 시간 차 107 s 이상) |

### R90 막힌 줄마다 대기 카드 (지금 상태는 위 GPU 표 한 벌만 봄)

| 줄 | 열리면 바로 띄울 카드 |
|---|---|
| Kaggle T4×2 | Avkir LB 결과대로: 두 번째 읽기(≥ 0.736) 또는 Kimi 시간 가드 고친 판(≤ 0.733) |
| Kaggle TPU | 없음 — v6e 열리면 H16 TPU 학습 재개 검토 |
| Colab T4 | H89 이어 하기 판독기(세션 받으면 놓지 않음) |
| PC 3060 | H85 결과 뒤 · 웹 조사 12-14 17:37 카드 |

## 가설

| # | 가설 | 기대 | 결과 |
|---|---|---|---|
| (v21에서 이어짐) | v21-H83 Av734q38b2(A 위 q38r, R88 PASS) — 12-14 09:02 제출 예약, 'Avkir 위 q38r 관문' 칸 | +0.002 ~ +0.006 × 0.45 | 예약 |
| (v21에서 이어짐) | v21-H85 Gemma-2-9B L26 NF4 LoRA 정직 5 fold(PC 밤샘, 07:50 fold 끝 예정) | — | 진행 |
| (v21에서 이어짐) | v21-H89 Colab 이어 하기 Llama-3.2-3B NF4 LoRA 정직 5 fold(design 7092fbe · 코드 7f58938, CPU dry-run 끊김 → 이어 감 PASS) | — | 스크립트 준비 끝, 다음 Colab 세션부터 relay |
| v22-H1 | **Avkir + q38r 빌드 + R88 리허설(R93 결과 전)**: q38b2 LB ≥ 0.736이면 낼 판. q38r(낮은 확신 25 %, anytime, bnb) Avkir 융합 앞, 다른 단계 덮개 안 줄이는 자리 | +0.002 × 0.3 | 리허설 ntl-v22-h1-avkirq38rehearsal **RUNNING 06:36**(약 0.8h). q38r 자리 = ATLAS 뒤(셀 88 앞, ATLAS 덮개 안 줄임), 장부: 다른 단계 덮개 변화 0 · q38r 덮개 @S10 6.70h 1,014행 · 끝 8.27h. design 2e8a2bd · 빌드 8c4ae05 |
