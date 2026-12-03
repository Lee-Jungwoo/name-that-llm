"""실험 15-H3 P0 판정 입력 (설계 5장 규칙을 그대로 적용, 판정은 S2·S1). 블렌드·게이트 계산은 하지 않습니다(그것은 tools/eval/ntl_eval.py).
입력: out/v15/H3/h3_p0_fold0_logits.npz (L_42, L_1042, S1, y), out/v15/H3/run_p0/ntl_lora_v15h3_stage1_val.jsonl (Stage 1 곡선 8점).
사용: /home/linux/jw/venv-ntl/bin/python -I analysis_v15/H3_qwen8b_l24/p0_decision.py [--npz ...] [--curve ...] > analysis_v15/H3_qwen8b_l24/logs/h3_p0_decision.log
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--npz", default=str(ROOT / "out/v15/H3/h3_p0_fold0_logits.npz"))
ap.add_argument("--curve", default=str(ROOT / "out/v15/H3/run_p0/ntl_lora_v15h3_stage1_val.jsonl"))
a = ap.parse_args()

# 설계 5장 (실행 전 고정)
REF_8B, REF_4B = 0.5630, 0.5426      # budget_ladder 예산 A fold 0: 8B 앞 18층, 4B 앞 18층
P01_THR = REF_8B - 0.010             # 0.5530
NOISE = 0.02                          # fold 0 540행 단독 BA 차이 SD 약 0.02 (추정)

z = np.load(a.npz)
y = z["y"]
ba = {k: balanced_accuracy_score(y, z[k].argmax(1)) for k in ("L_42", "L_1042", "S1")}
mean = (ba["L_42"] + ba["L_1042"]) / 2
pts = {}
for line in open(a.curve):
    d = json.loads(line)
    pts[(d["n_steps"], d["step"])] = d
curve = [pts[k] for k in sorted(pts)]
assert len(curve) == 8, f"Stage 1 곡선 점이 8개가 아닙니다: {len(curve)}"
n = curve[-1]["n_steps"]
assert curve[-1]["step"] == n, "마지막 점이 끝 스텝이 아닙니다."
p75 = [d for d in curve if abs(d["step"] / n - 0.75) < 1e-6 or d["step"] == -(-n * 6 // 8)]
assert len(p75) == 1, p75
rise = curve[-1]["val_ba"] - p75[0]["val_ba"]
gap = REF_4B - mean

p01 = mean >= P01_THR
struct = "L24M" if p01 else "L18A"
if mean < REF_4B:
    p02 = "기각" if rise <= gap else "미결(예산 부족)"
else:
    p02 = "해당 없음"
round_flip = (round(mean, 4) >= P01_THR) != p01 or ((round(mean, 4) < REF_4B) != (mean < REF_4B))

print("== H3 P0 판정 입력 (설계 5장 규칙을 기계적으로 적용, 판정은 S2·S1)")
print(f"  Stage 2 fold 0 단독 BA (540행, 1순위 기준): 시드 42 {ba['L_42']:.4f} | 시드 1042 {ba['L_1042']:.4f} | "
      f"두 시드 평균 {mean:.4f} (원값 {mean!r})")
print(f"  참고: Stage-1만 fold 0 단독 BA {ba['S1']:.4f} | 두 시드 로짓 평균의 BA {balanced_accuracy_score(y, ((z['L_42'] + z['L_1042']) / 2).argmax(1)):.4f} | "
      f"시드 1순위 불일치율 {float((z['L_42'].argmax(1) != z['L_1042'].argmax(1)).mean()):.4f}")
print("  Stage 1 곡선 (Stage-1만 fold 0 540행 BA): " + " | ".join(f"{d['step']}/{n} ({d['step'] / n:.1%}) {d['val_ba']:.4f}" for d in curve))
print(f"  P0-1 구조 선택: 두 시드 평균 {mean:.4f} ≥ {P01_THR:.4f} (= 0.5630 − 0.010) -> {p01} -> 본 학습 구조 {struct}"
      + (f" | 문턱과 차이 {mean - P01_THR:+.4f}, ±{NOISE} 안이라 잡음 안" if abs(mean - P01_THR) < NOISE else ""))
print(f"  오름폭 = 100% 점 BA {curve[-1]['val_ba']:.4f} − 75% 점 BA {p75[0]['val_ba']:.4f} = {rise:+.4f} | (0.5426 − 두 시드 평균) = {gap:+.4f}")
print(f"  P0-2: 두 시드 평균 < 0.5426 {mean < REF_4B} | 오름폭 ≤ (0.5426 − 평균) {rise <= gap} -> {p02}")
print(f"  같은 예산 비교 (budget_ladder 예산 A fold 0): 8B 앞 18층 0.5630 대비 {mean - REF_8B:+.4f} | 4B 앞 18층 0.5426 대비 {mean - REF_4B:+.4f}")
if round_flip:
    print("  주의: 넷째 자리 반올림 값과 원값의 판정이 다릅니다. 원값으로 판정했습니다.")
print(f"P0 판정 입력: 평균 {mean:.4f} (원값 {mean!r}) | P0-1 {p01} -> 구조 {struct} | 오름폭 {rise:+.4f} vs (0.5426 − 평균) {gap:+.4f} | "
      f"P0-2 {p02} | 본 학습 {'시작' if p02 == '해당 없음' else '안 함'}")
print("### H3 P0 DECISION 끝")
