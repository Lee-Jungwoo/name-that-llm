"""실험 11-H11: 노트북의 deb_stage2_weights(설계 4장 가중치 식)를 CPU에서 단위 점검합니다. 가볍습니다(1코어, 수 초).

노트북 name_that_llm_v11_H11.ipynb의 DeBERTa 함수 셀에서 deb_stage2_weights 정의만 ast로 떼어 exec합니다(복사본 없음).
fold는 analysis_v4/oof_v4.npz의 fold(Kaggle 커널 분할), 라벨은 같은 파일의 y. 공개 행 라벨은 out/v11/H11/ntl_h11_aug_stage2.csv
(없으면 라벨마다 600개를 만든 가짜 라벨로 점검하고 그렇게 적음).
점검: (1) 공개 행 0개 -> (None, None) = weights=None 경로, (2) 라벨별 무게 합(정규화 전) = 그 라벨의 train 행 수,
      (3) 정규화 뒤 평균 1, (4) 세 종류 값의 비 1 : 2/3 : (1/3)·n_t/600, (5) 예상 스텝·warmup (deb_train_stage 식).
사용: .venv/bin/python -I analysis_v11/H11_aug_stage2/weights_check.py > analysis_v11/H11_aug_stage2/logs/weights_check.log
"""
import ast, json, math, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
nb = json.loads((ROOT / "name_that_llm_v11_H11.ipynb").read_text(encoding="utf-8"))
cell = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "def deb_stage2_weights" in "".join(c["source"]))
fn = next(n for n in ast.parse(cell).body if isinstance(n, ast.FunctionDef) and n.name == "deb_stage2_weights")
src = ast.get_source_segment(cell, fn)
cfg_cell = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "".join(c["source"]).startswith("import gc, glob"))
LABELS = eval(cfg_cell[cfg_cell.index("LABELS = [") + 9:cfg_cell.index("]", cfg_cell.index("LABELS = [")) + 1])
K = len(LABELS)
L2I = {l: i for i, l in enumerate(LABELS)}
G = {"np": np, "K": K}
exec(src, G)
f = G["deb_stage2_weights"]
SHARE = 1 / 3
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"  {name}: {'참' if cond else '거짓'}")


z = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
y, fold = z["y"].astype(int), z["fold"].astype(int)
aug_csv = ROOT / "out/v11/H11/ntl_h11_aug_stage2.csv"
if aug_csv.exists():
    a = pd.read_csv(aug_csv, keep_default_na=False)
    y_aug = a.model.map(L2I).values.astype(int)
    print(f"공개 행 라벨: {aug_csv.relative_to(ROOT)} {len(a):,}행 {a.model.value_counts().to_dict()}")
else:
    y_aug = np.repeat([L2I[l] for l in ("gemini-3.7-flash", "gemini-3.8-flash", "kimi-k3", "qwen3.8-max")], 600)
    print("공개 행 파일이 아직 없어 라벨마다 600개인 가짜 라벨로 점검합니다.")
tgt = np.bincount(y_aug, minlength=K) > 0
print(f"점검한 함수 (노트북 셀에서 떼어 냄, {len(src.splitlines())}줄), φ = {SHARE:.6f}, 대상 라벨 {[LABELS[k] for k in np.where(tgt)[0]]}")

print("(1) 공개 행 0개")
w0, i0 = f(y[fold != 0], np.zeros(0, dtype=int), SHARE)
check("deb_stage2_weights가 (None, None)을 돌려줌 -> deb_train_stage(weights=None), v10과 같은 경로", w0 is None and i0 is None)

for k in list(range(5)) + ["full"]:
    idx = np.arange(len(y)) if k == "full" else np.where(fold != k)[0]
    yt = y[idx]
    w, info = f(yt, y_aug, SHARE)
    n_t = np.bincount(yt, minlength=K).astype(float)
    n_a = np.bincount(y_aug, minlength=K).astype(float)
    yy = np.concatenate([yt, y_aug])
    raw = w / info["scale"]
    sums = np.bincount(yy, weights=raw, minlength=K)
    n_rows = len(yy)
    steps = 2 * math.ceil(math.ceil(n_rows / 8) / 2)
    print(f"fold {k}: 행 train {len(yt):,} + 공개 {len(y_aug):,} = {n_rows:,} | 스텝 {steps}, warmup {max(1, int(steps * 0.1))} | "
          f"정규화 상수 {info['scale']:.4f} | 가중치 대상 아닌 train {info['w_other']:.4f}, 대상 train {info['w_tgt_train']:.4f}, 공개 {info['w_aug']} | "
          f"최소 {w.min():.4f} 최대 {w.max():.4f} 평균 {w.mean():.6f} | 대상 라벨 train 행 수 {n_t[tgt].astype(int).tolist()}")
    check("(2) 라벨별 무게 합(정규화 전) = 그 라벨의 train 행 수 (18개 라벨, 차이 ≤ 1e-9)", np.abs(sums - n_t).max() <= 1e-9)
    check("(3) 정규화 뒤 평균 1 (차이 ≤ 1e-12)", abs(w.mean() - 1) <= 1e-12)
    r_oth = raw[:len(yt)][~tgt[yt]]
    r_tt = raw[:len(yt)][tgt[yt]]
    r_aug = raw[len(yt):]
    exp_aug = SHARE * n_t[y_aug] / 600
    check("(4) 비 대상 아닌 train 1 : 대상 train 2/3 : 공개 (1/3)·n_t/600 (정규화 전 값, 차이 ≤ 1e-12)",
          np.abs(r_oth - 1).max() <= 1e-12 and np.abs(r_tt - 2 / 3).max() <= 1e-12 and np.abs(r_aug - exp_aug).max() <= 1e-12
          and np.array_equal(n_a[tgt], np.full(tgt.sum(), 600.0)))
    print(f"      공개 행 몫: 행 {len(y_aug) / n_rows:.3f}, 무게 {w[len(yt):].sum() / w.sum():.4f}")
print("== 가중치 점검 통과 ==" if ok else "== 가중치 점검 실패 ==")
sys.exit(0 if ok else 1)
