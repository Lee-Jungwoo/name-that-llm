"""v18-H6 B: 우리 H11 log-확률을 공개 Stage 1 최종 로짓(final-logits.npz)에 로그 공간 가중으로 섞는다.

공개 infer.py의 save_final_logits: npz(ids, labels = sorted(train.model.unique()), logits = log 확률 또는 Sinkhorn 섞은 로그 점수).
섞기: mixed = log_softmax((1 − w)·log_softmax(공개) + w·log_softmax(우리 H11 로짓 / T)), 라벨은 이름으로 맞춤.
결과를 같은 npz 자리에 다시 쓰고(원본은 .h6_orig.npz로 남김), submission(id, model)도 argmax로 다시 쓴다.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def log_softmax(x):
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def mix_into_final(final_npz, h11_npz, w, sub_path):
    """status != ok 이거나 w <= 0이면 아무것도 바꾸지 않는다. 돌려주는 값: 기록 dict."""
    rec = dict(w=float(w), final=str(final_npz), h11=str(h11_npz))
    z11 = np.load(h11_npz, allow_pickle=False)
    rec["h11_status"] = str(z11["status"])
    rec["h11_rec"] = json.loads(str(z11["rec"]))
    if rec["h11_status"] != "ok" or w <= 0:
        rec["changed"] = 0
        rec["applied"] = False
        return rec
    zf = np.load(final_npz, allow_pickle=False)
    ids_f = zf["ids"].astype(str)
    labels_f = [str(v) for v in zf["labels"]]
    lf = zf["logits"].astype(np.float64)
    ids_h = z11["ids"].astype(str)
    labels_h = [str(v) for v in z11["labels"]]
    assert (ids_f == ids_h).all(), "H11 test id 순서가 공개 final-logits와 다릅니다."
    assert sorted(labels_f) == sorted(labels_h) and len(set(labels_f)) == len(labels_f) == 18, (labels_f, labels_h)
    order = [labels_h.index(l) for l in labels_f]   # 우리 열 → 공개 열 순서
    T = float(z11["T"])
    lh = log_softmax(z11["logits"].astype(np.float64)[:, order] / T)
    assert np.isfinite(lf).all() and np.isfinite(lh).all()
    lp = log_softmax(lf)
    mixed = log_softmax((1.0 - w) * lp + w * lh)
    before, after = lp.argmax(1), mixed.argmax(1)
    rec.update(T=T, changed=int((before != after).sum()), rows=int(len(ids_f)), applied=True,
               h11_agree_with_public=float((lh.argmax(1) == before).mean()))
    orig = Path(str(final_npz).replace(".npz", ".h6_orig.npz"))
    shutil.copy(final_npz, orig)
    np.savez(final_npz, ids=zf["ids"], labels=zf["labels"], logits=mixed)
    sub = pd.read_parquet(sub_path)
    assert list(sub.id.astype(str)) == list(ids_f) or set(sub.id.astype(str)) == set(ids_f), "submission id가 final-logits와 다릅니다."
    pred = pd.Series([labels_f[i] for i in after], index=ids_f)
    sub["model"] = sub.id.astype(str).map(pred).values
    assert sub.model.notna().all() and sub.model.isin(labels_f).all()
    sub.to_parquet(sub_path, index=False)
    rec["sub_counts"] = sub.model.value_counts().to_dict()
    return rec
