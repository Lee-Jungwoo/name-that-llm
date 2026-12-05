"""실험 15-H6c P0 판정 입력 (H6c design.md 5장 = PC H6 design.md 5장 규칙 그대로, 판정은 S1). pc_h6/p0_decision_h6.py 복사본: 입력 경로(out/v15/H6c/)와 표시 줄만 바꿈. 블렌드·게이트 계산은 하지 않습니다(그것은 tools/eval/ntl_eval.py).
analysis_v15/H3_qwen8b_l24/p0_decision.py를 복사해 H6 5장 규칙(시드 42 하나, 문턱 0.5630)으로 바꿨습니다.
입력: out/v15/H6/h6_p0_fold0_logits.npz (L_42, S1, y), out/v15/H6/run_p0/ntl_lora_v15h6_stage1_val.jsonl (Stage 1 곡선 8점).
사용: /home/linux/jw/venv-ntl/bin/python -I analysis_v15/H6_qwen14b/p0_decision_h6.py [--npz ...] [--curve ...] > analysis_v15/H6_qwen14b/logs/h6_p0_decision.log
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--npz", default=str(ROOT / "out/v15/H6c/h6_p0_fold0_logits.npz"))  # H6c
ap.add_argument("--curve", default=str(ROOT / "out/v15/H6c/run_p0/ntl_lora_v15h6_stage1_val.jsonl"))  # H6c
a = ap.parse_args()

# 설계 5장 (실행 전 고정)
THR = 0.5630      # budget_ladder 예산 A fold 0: Qwen3-8B-Base 앞 18층 attention LoRA (v12-H6). P0 통과 = BA ≥ 0.5630
REF_4B = 0.5426   # 참고: 같은 예산 4B 앞 18층
NOISE = 0.02      # fold 0 540행 단독 BA 차이 SD 약 0.02 (budget_ladder 머리말, 추정)

z = np.load(a.npz)
y = z["y"]
ba = balanced_accuracy_score(y, z["L_42"].argmax(1))
ba_s1 = balanced_accuracy_score(y, z["S1"].argmax(1))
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
gap = THR - ba

if ba >= THR:
    res = "통과"
else:
    res = "기각 제안" if rise <= gap else "미결(예산 부족)"
flip = (round(ba, 4) >= THR) != (ba >= THR)
noise = abs(ba - THR) < NOISE

print("== H6c P0 판정 입력 (설계 5장 규칙을 기계적으로 적용, 판정은 S1)")  # H6c
print(f"  Stage 2 fold 0 단독 BA (540행, 시드 42, 1순위 기준): {ba:.4f} (원값 {ba!r}) | 참고: Stage-1만 fold 0 단독 BA {ba_s1:.4f}")
print("  Stage 1 곡선 (Stage-1만 fold 0 540행 BA): " + " | ".join(f"{d['step']}/{n} ({d['step'] / n:.1%}) {d['val_ba']:.4f}" for d in curve))
print(f"  오름폭 = 100% 점 BA {curve[-1]['val_ba']:.4f} − 75% 점 BA {p75[0]['val_ba']:.4f} = {rise:+.4f} | (0.5630 − BA) = {gap:+.4f}")
print(f"  같은 예산 비교 (budget_ladder 예산 A fold 0): 8B 앞 18층 0.5630 대비 {ba - THR:+.4f}"
      + (f" (±{NOISE} 안, 잡음 안)" if noise else "") + f" | 4B 앞 18층 0.5426 대비 {ba - REF_4B:+.4f}")
if flip:
    print("  주의: 넷째 자리 반올림 값과 원값의 판정이 다릅니다. 원값으로 판정했습니다.")
print(f"P0 판정 입력: fold 0 BA {ba:.4f} (원값 {ba!r}) vs 문턱 0.5630 -> {ba >= THR} | 오름폭 {rise:+.4f} vs (0.5630 − BA) {gap:+.4f} | "
      f"결과 {res}{' (문턱 ±0.02 안, 잡음 안)' if noise else ''} | 본 학습 {'시작' if res == '통과' else '안 함'}")
print("### H6c P0 DECISION 끝")  # H6c
