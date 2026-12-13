# v21-H87 design: Avkir 시간 가드 판 — Kimi 문 열기(R93 결과 전 빌드 · R88 리허설) — 1단계 관문

- 2026-12-14 04:3x KST. T1 v21-H87(task_bebd2c75733e, dispatch ctx_43c31b1d78ab). 상위 S1. 근거: S8 33회 `out/orchestration/reflection_20261214-0420.md` 3.3 · spec_v21 R92 · R93 · R94.
- 비교 기준(R18): v21 = Av734p20(LB 0.734). 바탕 판: **Avkir**(`analysis_v21/H41_kirilltym/kernel_Avkir/ntl-v21-h41-avkir.ipynb`, V27 바이트, 제출 59807275 채점 중).
- 외부 가중치: 새것 없음(1단계는 CPU로 로그 · 코드만 읽음).
- 승인: 서버 CPU 1h, Kaggle GPU ≤ 1.5h, 제출 0.

## 0. 가설 한 줄
Avkir의 S10 · V1 · 형제 단계 가운데 test와 무관해 미리 계산할 수 있는 몫을 빼면(Av734tp 꼴), 우리 노드에서 Kimi 문(`9h − 1,800 − 경과 ≥ 3,000 s`)이 열린다.

## 1. 1단계 관문(결과 전, 브리프 그대로)
- 바꾸는 요소 하나: '미리 계산한 산출 입력 + 그 셀(부분) 건너뜀'(R94, 다른 단계 추가 없음).
- **미리 계산 가능한 단계 합 T_pre < 0.25h(900 s) → 카드 닫음(빌드 · Kaggle 안 함).** ≥ 0.25h면 2 ~ 3단계(빌드 · 동치 점검 · R88 리허설)로 감.
- 셈하는 '미리 계산 가능' = 출력이 test 행에 의존하지 않고, 산출물을 입력 데이터셋으로 실어 같은 비트(H11 K2 꼴 max|Δ| = 0)를 재현할 수 있는 계산. **입력 복사 · 압축 풀기 같은 실행마다의 I/O 준비는 셈하지 않음**(산출이 아니라 디스크 배치라 읽기 자체가 남음). 따로 상한 줄로만 적음.
- 근거 숫자는 새로 재지 않고 이미 있는 실측을 씀(CPU 0.5h):
  - S10 안 gauss train 패스: v21-H11 K2(`analysis_v21/H11_s10pre/results/h11_verdict.json`, A의 같은 q14v5 · q8v5 spec · 같은 train 2,699행).
  - V1 PB-115 맞춤 · 형제 잔차 맞춤 · 셀 15 준비: v21-H84 리허설(`analysis_v21/H84_avkirrehearsal/logs/rehearsal/report.json` · `kernel.log`).
  - Avkir infer.py · gauss.py의 해당 길이 A와 같은 일을 하는지는 코드로 확인(train을 마지막 어댑터 하나로만 featurize하는가, spec bs · keep · max_len · dp).
- Kimi 문 여유 점검(참고 줄): H84 장부 @S10 6.70h 남음 2,242 s → 필요 +758 s. T_pre가 이를 넘는지 함께 적음.

## 2. 2 ~ 3단계(관문 통과 때만)
- Av734tp(v21-H11 · H15) 꼴: K1 미리 계산 커널 → 데이터셋 → Avkir 사본에 TRPRE 찾기 + `--gauss_pre`만, K2 동치 점검(max|ΔZtr| ≤ 1e-3, gauss argmax ≥ 0.999, pre · live LP 같음), R88 리허설(H84 꼴, 문턱: Kimi scored_rows > 0 ∧ V1 · ATLAS rows ≥ H84 ∧ 출력 행 = 입력). FAST_COMMIT · 제출 요청서 새 슬러그. push · 제출은 S1.

## 3. 결정 나무 줄(R92, 결과 전)
- 관문 통과 시: Avkir ≤ 0.735 → 이 판 바로 냄 · ≥ 0.736 → 'Avkir + Kimi 문 열림'을 v22 위 + 재는 칸으로.
- 관문 닫힘 시: 시간 가드 판은 없음 → Avkir 결과는 H84 표 · reflection 3.1 그대로(아래 result에 줄로 적음).

## 4. 시간
- 서버 CPU 약 0.2h(읽기 · 작은 장부 스크립트). Kaggle 0(관문 닫히면).
