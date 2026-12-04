"""재는 일 v15-R1 (가): 커널 출력에서 BA90과 기울기(design.md 2.4절 식 그대로)를 계산해 찍습니다. CPU, 몇 초.

입력(기본 out/v15/R1/kernel_out): ntl_lora_v15r1_90k_stage1_val.jsonl(Stage 1 검증 8점), ntl_lora_v15r1_90k_stage1_fold0.npz(Stage 1만),
ntl_lora_v15r1_90k_oof_fold0.npz(Stage 2 fold 0). 곡선은 logs/curve_stage1.csv로도 남깁니다.
사용: .venv/bin/python -I analysis_v15/R1_ladder90k/ladder_result.py [출력 폴더]
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "out/v15/R1/kernel_out"
TAG = "v15r1_90k"
K = 18
# design.md 2.4절 (결과 전 고정)
N_A, BA_A = 44984, 0.5426
N_B, BA_B, BA_B_TRAIN_KERNEL = 230950, 0.5870, 0.5852
S1_B = 0.5611
N_R1, N_ADD, GATE_RATIO, THRESH = 90000, 72829, 0.47, 0.007


def ba(y, pred):
    return float(np.mean([(pred[y == k] == k).mean() for k in np.unique(y)]))


def main():
    v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    pos = {i: j for j, i in enumerate(v10["ids"])}
    print(f"== 0. 입력 {OUT}")
    res = {}
    for key, name in (("s1", f"ntl_lora_{TAG}_stage1_fold0.npz"), ("s2", f"ntl_lora_{TAG}_oof_fold0.npz")):
        z = np.load(OUT / name)
        idx = np.array([pos[i] for i in z["ids"]])
        assert z["oof"].shape == (540, K) and np.isfinite(z["oof"]).all()
        assert (v4["fold"][idx] == 0).all() and (v10["y"][idx] == z["y"]).all() and len(set(idx.tolist())) == 540
        res[key] = ba(z["y"], z["oof"].argmax(1))
        v9 = ba(z["y"], v10["lora_logits"][idx].argmax(1))
        print(f"  {name}: {z['oof'].shape}, ids·y가 기준 OOF의 fold 0과 같음 | 단독 BA {res[key]:.4f} | 같은 행의 v9 LoRA(예산 B) {v9:.4f}")
    val = [json.loads(l) for l in open(OUT / f"ntl_lora_{TAG}_stage1_val.jsonl")]
    print(f"\n== 1. Stage 1 검증 곡선 (fold 0 {val[0]['n_rows']}행, {len(val)}점)")
    print("  | 스텝 | 비율 | 검증 손실 | BA |")
    lines = ["step,frac,val_loss,val_ba"]
    for d in val:
        print(f"  | {d['step']} | {d['step'] / d['n_steps']:.3f} | {d['val_loss']:.4f} | {d['val_ba']:.4f} |")
        lines.append(f"{d['step']},{d['step'] / d['n_steps']:.4f},{d['val_loss']:.6f},{d['val_ba']:.6f}")
    (Path(__file__).resolve().parent / "logs/curve_stage1.csv").write_text("\n".join(lines) + "\n")
    q = len(val) * 3 // 4
    print(f"  마지막 1/4 구간(점 {q} → {len(val)}) BA 오름폭 {val[-1]['val_ba'] - val[q - 1]['val_ba']:+.4f} | 검증 손실 변화 {val[-1]['val_loss'] - val[q - 1]['val_loss']:+.4f}")
    print(f"  Stage 1만 fold 0 BA {res['s1']:.4f} (예산 B 0.5611 대비 {res['s1'] - S1_B:+.4f})")

    ba90 = res["s2"]
    la, lb, ln = math.log2(N_R1 / N_A), math.log2(N_B / N_R1), math.log2((N_B + N_ADD) / N_B)
    print(f"\n== 2. 기울기 (design.md 2.4절, BA90 = Stage 2 fold 0 단독 BA = {ba90:.4f})")
    print(f"  log2(90,000 / 44,984) = {la:.4f} | log2(230,950 / 90,000) = {lb:.4f} | log2((230,950 + 72,829) / 230,950) = {ln:.4f}")
    for lab, bb in (("예산 B 0.5870 (스펙)", BA_B), ("예산 B 0.5852 (v9 학습 커널, 같은 추론 배치, 참고)", BA_B_TRAIN_KERNEL)):
        s_lo, s_hi = (ba90 - BA_A) / la, (bb - ba90) / lb
        single = s_hi * ln
        gate = single * GATE_RATIO
        print(f"  [{lab}] s_lo {s_lo:+.4f} | s_hi {s_hi:+.4f} (행 수 2배당) | N = 72,829 단독 fold 0 예상 {single:+.4f} | 게이트 뒤 예상 {gate:+.4f} "
              f"→ +0.007 이상 {'참' if gate >= THRESH else '거짓'}")
    two = (BA_B - BA_A) / math.log2(N_B / N_A)
    interp = BA_A + two * la
    print(f"  두 점(A·B) 직선: 기울기 {two:.4f}, 직선 위의 BA90 {interp:.4f} | 실제 − 직선 {ba90 - interp:+.4f} (fold 0 SD 약 0.02의 {(ba90 - interp) / 0.02:+.1f}배)"
          f" | 문턱 위가 되는 BA90 ≤ {BA_B - THRESH / (GATE_RATIO * ln) * lb:.4f}")
    print(f"  잡음: BA90 ± 0.02 → s_hi ± {0.02 / lb:.4f} → 게이트 뒤 예상 ± {0.02 / lb * ln * GATE_RATIO:.4f}")
    print("\n== 판정 입력 (판정은 S1)")
    s_lo, s_hi = (ba90 - BA_A) / la, (BA_B - ba90) / lb
    print(f"  BA90 {ba90:.4f} | Stage 1만 {res['s1']:.4f} | s_lo {s_lo:+.4f} | s_hi {s_hi:+.4f} | N = 72,829 게이트 뒤 예상 {s_hi * ln * GATE_RATIO:+.4f} (문턱 +0.007)")
    print("### LADDER 끝")


if __name__ == "__main__":
    main()
