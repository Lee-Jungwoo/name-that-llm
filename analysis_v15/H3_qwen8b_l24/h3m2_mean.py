# 실험 15-H3m2: 두 시드(42 = H3m, 1042 = H3m2) OOF·test 로짓 평균 npz를 만듭니다(설계 11장). CPU, 1초 안.
#   입력: out/v15/H3/oof.npz (시드 42), out/v15/H3/s1042/oof.npz (시드 1042)
#   출력: out/v15/H3/s1042/oof_mean2.npz (키 oof, test, y, fold, ids, test_ids, labels; ntl_eval.py --cand ...:oof)
# 사용 (저장소 루트): /home/linux/jw/venv-ntl/bin/python -I analysis_v15/H3_qwen8b_l24/h3m2_mean.py
import hashlib
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "out/v15/H3/oof.npz"
B = ROOT / "out/v15/H3/s1042/oof.npz"
OUT = ROOT / "out/v15/H3/s1042/oof_mean2.npz"

a, b = np.load(A), np.load(B)
for k in ("y", "fold", "ids", "test_ids", "labels"):
    assert (a[k] == b[k]).all(), f"{k}가 두 시드 파일에서 다릅니다"
assert a["oof"].shape == b["oof"].shape == (2699, 18), (a["oof"].shape, b["oof"].shape)
assert np.isfinite(a["oof"]).all() and np.isfinite(b["oof"]).all()
oof = ((a["oof"] + b["oof"]) / 2).astype(np.float32)
test = ((a["test"] + b["test"]) / 2).astype(np.float32)
np.savez(OUT, oof=oof, test=test, y=a["y"], fold=a["fold"], ids=a["ids"], test_ids=a["test_ids"], labels=a["labels"])
y = a["y"]
ba = {n: balanced_accuracy_score(y, v.argmax(1)) for n, v in (("s42", a["oof"]), ("s1042", b["oof"]), ("mean2", oof))}
dis = float((a["oof"].argmax(1) != b["oof"].argmax(1)).mean())
md5 = hashlib.md5(OUT.read_bytes()).hexdigest()
print(f"단독 OOF BA: 시드 42 {ba['s42']:.4f} | 시드 1042 {ba['s1042']:.4f} | 두 시드 로짓 평균 {ba['mean2']:.4f} | "
      f"1순위 불일치율 {dis:.4f} | fold별 평균 BA " + " ".join(
          f"{balanced_accuracy_score(y[a['fold'] == k], oof[a['fold'] == k].argmax(1)):.4f}" for k in range(5)))
print(f"저장: {OUT} md5 {md5}")
print("== H3M2 MEAN DONE ==")
sys.exit(0)
