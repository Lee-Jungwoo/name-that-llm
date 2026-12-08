"""v18-H6b B0 (design 4.1): 받은 공개 fold OOF 파일을 ntl_eval.py --readers가 읽는 npz(키 ids, oof = log 확률, 우리 LABELS 순서, train 순서)로 바꾼다.

형식은 12-10 00:00 뒤에야 볼 수 있으므로 흔한 꼴 셋을 읽고, 모르는 꼴이면 내용 목록을 찍고 멈춘다(사람이 --key로 고름).
  ① npz 한 배열: ids + labels + (N, 18) 배열 하나 (또는 --key로 고른 하나)
  ② npz 판독기별 배열: 이름이 공개 V22 MODELS 칸(q14v5·q8v5·ll8v5 …)인 (N, 18) 배열 여럿 → V22 가중(--members, 기본 q14v5 3·q8v5 2·ll8v5 1)으로
     log 확률 가중 합을 다시 정규화(공개 infer.py의 tot = Σ w·log_softmax 꼴)
  ③ parquet·csv: id 열 + 18 라벨 이름 열
값 공간: 행 합 ≈ 1이고 음수 없음 → 확률(log), 행 logsumexp ≈ 0 → log 확률, 그 밖 → 로짓(log_softmax).
라벨: 파일에 labels(classes)가 있으면 이름으로 맞춤, 없으면 --labels-sorted일 때만 sorted(train.model.unique())로 봄.
행: ids로 train 순서에 맞춤. 덮지 못한 train 행이 있으면 멈춤(--allow-partial이면 그 행 NaN, ntl_eval 부분 행 모드).
사용: .venv/bin/python -I analysis_v18/H6b_v17reader/b0_convert.py --src <파일> --out <npz> [--key K] [--members q14v5:3,q8v5:2,ll8v5:1] [--labels-sorted]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/eval"))
import ntl_eval as E  # noqa: E402  (LABELS = 우리 순서)

ID_KEYS = ("ids", "id", "row_id", "train_ids", "oof_ids")
LAB_KEYS = ("labels", "classes", "label_names", "class_names")
DEF_MEMBERS = "q14v5:3,q8v5:2,ll8v5:1"


def log_softmax(x):
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def to_logp(a):
    a = np.asarray(a, dtype=np.float64)
    fin = np.isfinite(a).all(1)
    if not fin.any():
        raise SystemExit("값이 모두 비정상입니다.")
    s = a[fin]
    if (s >= -1e-9).all() and np.allclose(s.sum(1), 1.0, atol=1e-3):
        kind, out = "prob", np.log(np.clip(a, 1e-15, None))
    elif np.allclose(np.log(np.exp(s).sum(1)), 0.0, atol=1e-3):
        kind, out = "logprob", a.copy()
    else:
        kind, out = "logit", log_softmax(np.where(np.isfinite(a), a, 0.0))
    out[~fin] = np.nan
    return out, kind


def describe(z):
    return {k: (str(z[k].dtype), list(z[k].shape)) for k in z.files}


def load_table(path, train_labels):
    df = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)
    idc = [c for c in df.columns if str(c).lower() in ID_KEYS]
    labc = [c for c in df.columns if str(c) in train_labels]
    if not idc or len(labc) != 18:
        raise SystemExit(f"표 형식을 모름: 열 {list(df.columns)[:40]} (id 열 {idc}, 라벨 이름 열 {len(labc)}개)")
    return {"ids": df[idc[0]].astype(str).values, "labels": list(labc), "arrays": {"table": df[labc].values.astype(np.float64)}}


def load_npz(path, key, members, n_train):
    z = np.load(path, allow_pickle=True)
    print("npz 내용:", json.dumps(describe(z), ensure_ascii=False), flush=True)
    ids = next((z[k] for k in ID_KEYS if k in z.files and z[k].ndim == 1), None)
    labels = next(([str(v) for v in z[k]] for k in LAB_KEYS if k in z.files and z[k].ndim == 1 and len(z[k]) == 18), None)
    n = len(ids) if ids is not None else n_train
    cands = {k: z[k] for k in z.files if z[k].ndim == 2 and z[k].shape == (n, 18) and np.issubdtype(z[k].dtype, np.number)}
    if key:
        if key not in z.files:
            raise SystemExit(f"--key {key} 없음: {z.files}")
        arrays = {key: z[key]}
    else:
        hit = {m: cands[m] for m in members if m in cands}
        if hit:
            arrays = hit
        elif len(cands) == 1:
            arrays = cands
        else:
            raise SystemExit(f"(N, 18) 배열 {sorted(cands)}: 하나를 --key로 고르거나 --members 이름과 맞춰야 합니다.")
    return {"ids": None if ids is None else np.asarray(ids).astype(str), "labels": labels, "arrays": arrays}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-csv", default=str(ROOT / "data/name-that-llm/train.csv"))
    ap.add_argument("--key", default="")
    ap.add_argument("--members", default=DEF_MEMBERS)
    ap.add_argument("--labels-sorted", action="store_true")
    ap.add_argument("--assume-train-order", action="store_true", help="ids가 없을 때 행 순서 = train.csv 순서로 봄")
    ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args()
    train = pd.read_csv(a.train_csv, usecols=["id", "model"])
    tids = train.id.astype(str).values
    pub_sorted = sorted(train.model.unique())
    members = dict((m.split(":")[0], float(m.split(":")[1])) for m in a.members.split(",") if m)
    src = Path(a.src)
    d = load_table(src, pub_sorted) if src.suffix in (".parquet", ".csv") else load_npz(src, a.key, members, len(train))
    labels = d["labels"]
    if labels is None:
        if not a.labels_sorted:
            raise SystemExit("파일에 라벨 순서가 없습니다: 공개 순서(sorted)가 맞다는 근거를 본 뒤 --labels-sorted를 주세요.")
        labels = pub_sorted
    if sorted(labels) != sorted(E.LABELS):
        raise SystemExit(f"라벨 집합이 우리와 다름: {labels}")
    ids = d["ids"]
    if ids is None:
        if not a.assume_train_order:
            raise SystemExit("파일에 ids가 없습니다: 행 순서 = train.csv라는 근거를 본 뒤 --assume-train-order를 주세요.")
        ids = tids
    order = [labels.index(l) for l in E.LABELS]
    parts, kinds = [], {}
    for name, arr in d["arrays"].items():
        lp, kind = to_logp(arr)
        kinds[name] = kind
        w = members.get(name, 1.0) if len(d["arrays"]) > 1 else 1.0
        parts.append(w * lp[:, order])
    tot = np.sum(parts, axis=0)
    fin = np.isfinite(tot).all(1)
    tot[fin] = log_softmax(tot[fin])
    pos = {i: k for k, i in enumerate(ids)}
    if len(pos) != len(ids):
        raise SystemExit("ids가 겹칩니다.")
    out = np.full((len(train), 18), np.nan)
    hit = np.array([pos.get(t, -1) for t in tids])
    out[hit >= 0] = tot[hit[hit >= 0]]
    cover = int(np.isfinite(out).all(1).sum())
    extra = len(set(ids) - set(tids))
    y = train.model.map({l: i for i, l in enumerate(E.LABELS)}).values
    ba = float(E.wba(y[np.isfinite(out).all(1)], np.nan_to_num(out[np.isfinite(out).all(1)]).argmax(1))) if cover else float("nan")
    rec = dict(src=str(src), arrays=list(d["arrays"]), kinds=kinds, weights={k: members.get(k, 1.0) for k in d["arrays"]} if len(d["arrays"]) > 1 else {},
               labels_from="file" if d["labels"] is not None else "sorted(assumed)", rows_file=int(len(ids)), train_rows=int(len(train)),
               covered=cover, not_in_train=extra, standalone_ba_covered=round(ba, 4))
    print("변환 기록:", json.dumps(rec, ensure_ascii=False), flush=True)
    if cover < len(train) and not a.allow_partial:
        raise SystemExit(f"train {len(train)}행 중 {cover}행만 덮음 → 멈춤(--allow-partial이면 NaN 행으로 계속)")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, ids=tids.astype("U"), y=y, labels=np.array(E.LABELS), oof=out, rec=np.array(json.dumps(rec, ensure_ascii=False)))
    print(f"== B0 CONVERT OK == {a.out} (덮은 행 {cover}/{len(train)}, 단독 BA {ba:.4f})")


if __name__ == "__main__":
    main()
