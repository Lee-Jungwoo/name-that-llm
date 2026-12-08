"""v18-H7 C′: 공개 infer.py의 판독기 합(LP)에 우리 판독기 로그 확률을 한 칸으로 넣는다 (design.md 4.2).

공개 l24 판독기 칸은 LP[name] = log_softmax(머리 출력) × w 이다. 우리 H11 칸도 같은 꼴:
    LP['h11'] = log_softmax(H11 fold 평균 로짓 / T) × w      (T = H11 OOF 온도, h6_h11.py가 npz에 넣음)
라벨은 이름으로 맞추고(우리 순서 → 공개 LABELS 순서), test id 순서가 다르면 멈춘다(infer.py는 그 칸을 MEMBER FAILED로 넘김).
"""
import json

import numpy as np


def log_softmax(x):
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def ext_lp(npz_path, test_ids, labels, w, log=print):
    z = np.load(npz_path, allow_pickle=False)
    status = str(z["status"])
    rec = json.loads(str(z["rec"]))
    if status != "ok":
        raise RuntimeError(f"ext {npz_path}: status {status} ({str(rec.get('error', ''))[:200]})")
    ids = [str(v) for v in z["ids"]]
    test_ids = [str(v) for v in test_ids]
    if ids != test_ids:
        raise RuntimeError(f"ext {npz_path}: test id 순서가 다름 ({len(ids)} vs {len(test_ids)}, 같은 집합 {set(ids) == set(test_ids)})")
    ours = [str(v) for v in z["labels"]]
    labels = [str(v) for v in labels]
    if sorted(ours) != sorted(labels) or len(set(labels)) != 18:
        raise RuntimeError(f"ext {npz_path}: 라벨 집합이 다름 {ours} / {labels}")
    order = [ours.index(l) for l in labels]
    T = float(z["T"])
    x = z["logits"].astype(np.float64)[:, order] / T
    if not np.isfinite(x).all():
        raise RuntimeError(f"ext {npz_path}: 비정상 값")
    lp = log_softmax(x) * float(w)
    log(f"  ext: {npz_path} folds {[int(v) for v in z['folds']]} T {T:.3f} w {w} rows {len(ids)}")
    return lp
