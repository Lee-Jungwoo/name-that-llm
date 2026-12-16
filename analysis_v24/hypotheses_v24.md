# v24 가설 목록

기준: **v24 = den42pin** — 공개 dennis6886 `name-that-llm-glm-review-and-sibling-odds` v42(실측 0.744, run 383139218, 라이선스 표기 없음) ipynb 바이트 사본 + 환경 고정(docker 2757e0c7 · pinning original · 입력 판 고정), 커널 `blkbeansoymilk/ntl-v23-h4-den42pin` v1, 제출 59953643 **LB 0.744**(12-16 22:5x, R64‴). 규칙: `out/orchestration/spec_v24.md`(= spec_v23 이어받음 + 기준 절). v23 표는 `analysis_v23/hypotheses_v23.md`(닫힌 길 grep, R73).
- 문턱: 공개 사본 카드(R64) ≥ 0.746(그 판 실측). 순위용 ≥ 0.745. LB 채택 ≥ 0.746 · ≤ 0.742 닫음. R74 잡음 0.002.
- R100(바이트 사본은 환경 고정 그대로) 확정: 고정 사본 2 / 2 실측 재현(0.743 · 0.744), 고정 뗀 사본 0.730 · 0.736.

## 가설

| # | 가설 | 기대 | 결과 |
|---|---|---|---|
| v24-H1 | **autopilot 관문 ⑥ '환경 고정 유지' + 고정 사본 빌드 경로 → 다시 켬**(우리 최고 0.744, 문턱 0.745) | 공개 0.745+ 판 나오면 +0.001 이상 | **끝(23:0x)**: 고정 사본 빌드 + 관문 ⑥(이미지 digest · pinning · 입력 판 = 원본 채점 런) + 관문 ① den42pin 또는 V27 같은 모듈 ≥ 0.50, selftest PASS, dry-run 감시 30 · ≥ 0.745 판 0, autopilot pid 883229(상한 12-23 15:00). b45b604 · ae50c63 |
| v24-H2 | **R99: 0.744 공개 판 단계 중 den42pin과 겹치지 않는 것 합친 판** — design · E×p(CPU), ≥ +0.001일 때만 빌드 | +0.001 ~ 0.002 × p | **닫음**: 0.744 판 7개 중 6개는 같은 단계(atlas_rules WEIGHT 0.40 → 0.44, den42pin에 이미 들어 있음), 다른 단계는 aikhmelnytskyy S2(LoRA24 동점 깨기) 하나 — Δ_pub +0.001 × 1/5 → E×p +0.0002 < 0.001(R84), 게다가 den42 + S2 = aik40이 이미 공개 실측 0.744. 0ed201e · 25c5aeb |
