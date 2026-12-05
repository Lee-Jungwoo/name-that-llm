"""v15-R10 판정 입력 (design 7절): Stage 1 검증 곡선, fold 0 Stage 2 단독 BA, 미리 적은 띠.
블렌드·게이트·Sinkhorn·bootstrap은 여기서 하지 않습니다(그것은 tools/eval/ntl_eval.py). 여기서는 단독 BA와 곡선만 셉니다.
- 띠: BA >= 0.5830 "풀 전체 후보" / 0.5430 < BA < 0.5830 "같은 예산 8B-Base와 못 가림" / BA <= 0.5430 "기각".
- 오름폭: Stage 1 검증 곡선의 100% 점 BA - (70% 점 + 80% 점) / 2. 0.02보다 크면 "미결(예산 부족)" 표시를 함께 적음.
- 같은 스텝의 검증 점이 두 번 있으면(이어 하기) 뒤에 적힌 값을 씁니다.
- --base-out: v12-H6 8B-Base OOF의 fold 0 행만 담은 npz를 만듭니다(ntl_eval.py에 같은 행으로 넣어 옆에 적을 참고값용).
사용: python -I r10_verdict.py --val <stage1_val.jsonl> --piece <oof_fold0.npz> [--base-out <npz>] [--smoke]
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import r10lib as L

ap = argparse.ArgumentParser()
ap.add_argument("--val", required=True)
ap.add_argument("--piece", required=True)
ap.add_argument("--base-out")
ap.add_argument("--smoke", action="store_true", help="CPU smoke: 스텝 수·행 수 점검을 느슨하게")
a = ap.parse_args()
PASS, REJECT, RISE_TH = L.BASE_FOLD0_BA + 0.02, L.BASE_FOLD0_BA - 0.02, 0.02

# ---- Stage 1 검증 곡선
rows = [json.loads(l) for l in open(a.val) if l.strip()]
by_step = {}
for r in rows:
    by_step[r["step"]] = r  # 같은 스텝은 뒤에 적힌 값
n_steps = rows[-1]["n_steps"]
every = n_steps // 10
pts = [by_step.get(every * i) for i in range(1, 11)]
print(f"Stage 1 검증 곡선: {a.val} | 줄 {len(rows)}개, 스텝 {len(by_step)}개(같은 스텝 두 번 {len(rows) - len(by_step)}개), 전체 {n_steps}스텝, 10%마다 {every}스텝")
assert all(p is not None for p in pts), f"10% 점이 빠졌습니다: {[every * i for i in range(1, 11) if by_step.get(every * i) is None]}"
assert a.smoke or (n_steps == 5623 and all(p["n_rows"] == 540 for p in pts)), (n_steps, pts[0])
ba = np.array([p["val_ba"] for p in pts])
base = np.array(L.BASE_S1_CURVE)
print("| 진행 | 스텝 | 검증 손실 | BA (Embedding) | BA (8B-Base, v12-H6) | 차이 |")
print("|---|---|---|---|---|---|")
for i, p in enumerate(pts):
    print(f"| {10 * (i + 1)}% | {p['step']} | {p['val_loss']:.4f} | {ba[i]:.4f} | {base[i]:.4f} | {ba[i] - base[i]:+.4f} |")
rise = float(ba[9] - (ba[6] + ba[7]) / 2)
rise_base = float(base[9] - (base[6] + base[7]) / 2)
flag = rise > RISE_TH
print(f"마지막 1/4 오름폭(100% 점 - (70% 점 + 80% 점) / 2): Embedding {rise:+.4f} | 8B-Base {rise_base:+.4f} | 문턱 {RISE_TH:.2f} -> 미결 표시 {'켜짐' if flag else '꺼짐'}")
print(f"곡선 점별 차이(Embedding - Base) 평균 {float((ba - base).mean()):+.4f}, 최소 {float((ba - base).min()):+.4f}, 최대 {float((ba - base).max()):+.4f}")

# ---- fold 0 Stage 2 단독 BA
z = np.load(a.piece)
z10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
z4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
f0 = np.where(z4["fold"].astype(int) == 0)[0]
assert int(z["fold"]) == 0 and z["oof"].shape == (len(f0), 18) and np.isfinite(z["oof"]).all(), z["oof"].shape
assert (z["idx"] == f0).all() and (z["ids"] == z10["ids"].astype(str)[f0]).all() and (z["y"] == z10["y"][f0]).all() and (z["y"] == z4["y"][f0]).all()
cand_ba = float(balanced_accuracy_score(z["y"], z["oof"].argmax(1)))
print(f"fold 0 조각: {a.piece} | {z['oof'].shape[0]}행 x 18 | ids·y = oof_v10·oof_v4의 fold 0 행 | 라벨 수 {len(set(z['y'].tolist()))}")

zb = np.load(ROOT / "out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz")
assert (zb["ids"] == z10["ids"].astype(str)).all() and (zb["fold"] == z4["fold"]).all()
base_ba = float(balanced_accuracy_score(zb["y"][f0], zb["oof"][f0].argmax(1)))
assert round(base_ba, 4) == L.BASE_FOLD0_BA, base_ba
agree = float((zb["oof"][f0].argmax(1) == z["oof"].argmax(1)).mean())
both = int(((zb["oof"][f0].argmax(1) == z["y"]) & (z["oof"].argmax(1) == z["y"])).sum())
only_c = int(((zb["oof"][f0].argmax(1) != z["y"]) & (z["oof"].argmax(1) == z["y"])).sum())
only_b = int(((zb["oof"][f0].argmax(1) == z["y"]) & (z["oof"].argmax(1) != z["y"])).sum())
print(f"같은 540행에서 8B-Base(v12-H6 seed 42) 단독 BA {base_ba:.4f} (다시 계산) | 1순위 같음 {agree:.4f} | 둘 다 맞음 {both}, Embedding만 맞음 {only_c}, Base만 맞음 {only_b}")
if a.base_out:
    Path(a.base_out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.base_out, oof=zb["oof"][f0], ids=zb["ids"][f0], y=zb["y"][f0], fold=np.zeros(len(f0), dtype=int))
    print("8B-Base fold 0 행 npz:", a.base_out)

band = ("P0 통과: 풀 전체 후보" if cand_ba >= PASS else "기각(Base보다 낮음)" if cand_ba <= REJECT else "같은 예산 8B-Base와 못 가림")
print(f"R10 판정 입력 | fold 0 Stage 2 단독 BA {cand_ba:.4f} (같은 예산 8B-Base {L.BASE_FOLD0_BA:.4f}, 차이 {cand_ba - L.BASE_FOLD0_BA:+.4f}, 540행 한 점 SD 약 0.02) | "
      f"띠(통과 >= {PASS:.4f} / 기각 <= {REJECT:.4f}): {band} | Stage 1만 fold 0 BA(100% 점) {ba[9]:.4f} (Base {L.BASE_S1_FOLD0_BA:.4f}, 차이 {ba[9] - L.BASE_S1_FOLD0_BA:+.4f}) | "
      f"마지막 1/4 오름폭 {rise:+.4f} (Base {rise_base:+.4f}, 문턱 0.02): 미결(예산 부족) 표시 {'켜짐' if flag else '꺼짐'} | Embedding만 맞음 {only_c} / Base만 맞음 {only_b}"
      + (" | (smoke: 작은 가짜 모델 값)" if a.smoke else ""))
print("### R10 VERDICT 끝")
