# 재는 일 v15-R9b: H3m 시드들의 OOF·test 로짓 평균 npz (design.md 6장, 8장 개정). CPU, 1초 안.
# analysis_v15/H3_qwen8b_l24/h3m2_mean.py를 복사해 시드 목록으로 바꿈. 원 로짓(온도 1)을 행마다 단순 평균합니다.
#   기본 입력: seed 42 out/v15/H3/oof.npz, seed 1042 out/v15/H3/s1042/oof.npz, 그리고 out/v15/R9b/ntl_lora_v15r9b_s{2042,3042,4042}_oof.npz 중
#   있는 것 전부(끝난 시드 전부). 셋보다 적으면 멈춤(사용자 지시 12-06: 끝난 것 전부, 최소 셋).
#   기본 출력: out/v15/R9b/ntl_lora_v15r9b_mean<N>_oof.npz (N = 시드 수; 키 oof, test, y, fold, ids, test_ids, labels)
# 사용 (저장소 루트): .venv/bin/python -I analysis_v15/R9b_h3m_seed3/mean_seeds.py [--files 이름=경로 ... --out 경로]
import argparse
import hashlib
import itertools
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--files", nargs="*", default=None, help="이름=경로 (주면 기본 목록 대신)")
ap.add_argument("--out", default=None)
args = ap.parse_args()
if args.files:
    files = dict(f.split("=", 1) for f in args.files)
else:
    files = {"s42": ROOT / "out/v15/H3/oof.npz", "s1042": ROOT / "out/v15/H3/s1042/oof.npz"}
    for s in (2042, 3042, 4042):
        p = ROOT / f"out/v15/R9b/ntl_lora_v15r9b_s{s}_oof.npz"
        if p.exists():
            files[f"s{s}"] = p
names = list(files)
assert len(names) >= 3, f"끝난 시드가 {names}뿐입니다(최소 셋)."
out = Path(args.out or ROOT / f"out/v15/R9b/ntl_lora_v15r9b_mean{len(names)}_oof.npz")
z = {n: np.load(files[n]) for n in names}
for n in names:
    print(f"입력 {n}: {files[n]} md5 {hashlib.md5(Path(files[n]).read_bytes()).hexdigest()}")
a = z[names[0]]
for n in names[1:]:
    for k in ("y", "fold", "ids", "test_ids", "labels"):
        assert (a[k] == z[n][k]).all(), f"{k}가 {names[0]}와 {n} 파일에서 다릅니다"
for n in names:
    assert z[n]["oof"].shape == (2699, 18) and np.isfinite(z[n]["oof"]).all(), (n, z[n]["oof"].shape)
    assert z[n]["test"].shape == a["test"].shape and np.isfinite(z[n]["test"]).all(), n
oof = (sum(z[n]["oof"].astype(np.float64) for n in names) / len(names)).astype(np.float32)
test = (sum(z[n]["test"].astype(np.float64) for n in names) / len(names)).astype(np.float32)
out.parent.mkdir(parents=True, exist_ok=True)
np.savez(out, oof=oof, test=test, y=a["y"], fold=a["fold"], ids=a["ids"], test_ids=a["test_ids"], labels=a["labels"])
y, fold = a["y"], a["fold"]
ba = {n: balanced_accuracy_score(y, z[n]["oof"].argmax(1)) for n in names}
ba[f"mean{len(names)}"] = balanced_accuracy_score(y, oof.argmax(1))
print(f"시드 {len(names)}개 {names} | 단독 OOF BA: " + " | ".join(f"{n} {v:.4f}" for n, v in ba.items()))
for n in names + ["mean"]:
    v = oof if n == "mean" else z[n]["oof"]
    print(f"  fold별 단독 BA {n}: " + " ".join(f"{balanced_accuracy_score(y[fold == k], v[fold == k].argmax(1)):.4f}" for k in range(5)))
for p, q in itertools.combinations(names, 2):
    print(f"1순위 불일치율 {p} vs {q}: {float((z[p]['oof'].argmax(1) != z[q]['oof'].argmax(1)).mean()):.4f}")
print(f"저장: {out} md5 {hashlib.md5(out.read_bytes()).hexdigest()}")
print(f"MEAN_FILE {out}")
print("== R9B MEAN DONE ==")
sys.exit(0)
