"""v18-H5 머리 학습(서버 CPU, expq): 커널이 낸 임베딩 → 5-fold OOF 로그 확률 + 곡선 5점 + 제출 커널용 머리 npz.

사용: python heads.py <임베딩 폴더(train_emb.npz, pool_emb_*.npz)> <출력 폴더>
출력: oof.npz (oof (2699,18) 로그 확률, ids, y, fold, labels) — ntl_eval.py --readers 입력
      heads.npz (mu, sd, W, b: fold 5개 쌓음, labels, chk_ids·chk_emb: 제출 커널 일치 점검용 fold 0 행 540개)
      curve.json (풀 행 수별 OOF 단독 BA, fold별)
fold는 커널 분할 analysis_v4/oof_v4.npz (train.csv 행 순서와 같음, ids는 analysis_v10/oof_v10.npz로 대조).
"""
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qemb_lib as Q  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
curve_n = tuple(int(x) for x in sys.argv[3].split(",")) if len(sys.argv) > 3 else Q.CURVE_N
dst.mkdir(parents=True, exist_ok=True)
T0 = time.time()
log = lambda s: print(f"[{(time.time() - T0) / 60:6.1f}분] {s}", flush=True)

v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
assert [str(x) for x in v4["labels"]] == Q.LABELS
tr = np.load(src / "train_emb.npz", allow_pickle=True)
ids, Xtr, ytr = tr["ids"].astype(str), tr["emb"].astype(np.float32), tr["y"].astype(int)
assert (ids == v10["ids"].astype(str)).all() and (ytr == v4["y"]).all(), "train 순서·라벨이 기준과 다름"
fold = v4["fold"].astype(int)
chunks = sorted(glob.glob(str(src / "pool_emb_*.npz")))
if chunks:
    P = [np.load(c) for c in chunks]
    pos = np.concatenate([p["pos"] for p in P])
    Xp = np.vstack([p["emb"] for p in P]).astype(np.float32)[np.argsort(pos, kind="stable")]
    yp = np.concatenate([p["y"] for p in P]).astype(int)[np.argsort(pos, kind="stable")]
    pos = np.sort(pos)
    assert (pos == np.arange(len(pos))).all(), "풀 조각 위치가 앞에서부터 이어지지 않음"
else:
    Xp, yp = np.zeros((0, Xtr.shape[1]), np.float32), np.zeros(0, int)
log(f"train {Xtr.shape}, 풀 {Xp.shape} (층화 순서 앞부분), fold {np.bincount(fold).tolist()}, C {Q.HEAD_C}")

pts = sorted({n for n in curve_n if n < len(Xp)} | {len(Xp)})
curve, last = [], None
for n in pts:
    log(f"--- 곡선 점: 풀 {n:,}행")
    oof, heads = Q.oof_heads(Xtr, ytr, fold, Xp[:n], yp[:n], k=len(Q.LABELS), log=log)
    ba = Q.bal_acc(ytr, oof.argmax(1), len(Q.LABELS))
    per = [Q.bal_acc(ytr[fold == f], oof[fold == f].argmax(1), len(Q.LABELS)) for f in range(5)]
    curve.append(dict(pool_rows=n, oof_ba=round(ba, 4), fold_ba=[round(x, 4) for x in per]))
    log(f"[H5 곡선] 풀 {n:,}행 → 단독 OOF BA {ba:.4f} | fold {' '.join(f'{x:.4f}' for x in per)}")
    last = (oof, heads)
oof, heads = last
np.savez(dst / "oof.npz", oof=oof, ids=ids, y=ytr, fold=fold, labels=np.array(Q.LABELS))
chk = np.flatnonzero(fold == 0)
H = Q.stack_heads(heads)
np.savez(dst / "heads.npz", **H, labels=np.array(Q.LABELS), chk_ids=ids[chk], chk_emb=Xtr[chk].astype(np.float16),
         C=Q.HEAD_C, pool_rows=len(Xp))
rise = curve[-1]["oof_ba"] - curve[-2]["oof_ba"] if len(curve) > 1 else float("nan")
json.dump(dict(curve=curve, last_quarter_rise=round(rise, 4), C=Q.HEAD_C), open(dst / "curve.json", "w"), indent=1)
log(f"[H5] 단독 OOF BA {curve[-1]['oof_ba']:.4f} | 마지막 1/4 오름폭 {rise:+.4f} | 닫음 문턱 0.6027 | 출력 {dst}")
print("### H5 HEADS 끝")
