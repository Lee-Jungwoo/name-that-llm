"""v20-H9: 공개 OOF(amanatar oof bank) → ntl_eval 후보 꼴(ids, oof; 우리 LABELS 순서)로 바꾸고 단독 BA·정합 점검. CPU 수 초.

내려받은 npz는 allow_pickle=False로 숫자·문자 배열만 읽는다(groups 같은 object 배열은 읽지 않음).
출력: out/v20/H9/cand/<이름>.npz (ids, oof, y), 표준 출력(logs/k3_prep.log).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/eval"))
from ntl_eval import LABELS, wba  # noqa: E402

DL = ROOT / "out/v20/H9/dl"
OUT = ROOT / "out/v20/H9/cand"
OUT.mkdir(parents=True, exist_ok=True)

# 기준 순서·라벨·fold: ntl_eval Base와 같은 파일(v4 y·fold, v10 ids)
b = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
assert list(b["labels"]) == LABELS
ids0 = np.asarray(v10["ids"]).astype(str)
fold = np.asarray(b["fold"])
yt = np.asarray(b["y"])
print(f"기준: {len(ids0)}행, fold 크기 {np.bincount(fold).tolist()}, 라벨 = oof_v4 y")


def conv(name, ids, labels, x, y=None):
    ids = np.asarray(ids).astype(str)
    labels = list(np.asarray(labels).astype(str))
    assert sorted(labels) == sorted(LABELS), f"{name}: 라벨 집합이 다름"
    perm = [labels.index(l) for l in LABELS]
    x = np.asarray(x, dtype=np.float64)[:, perm]
    pos = {i: j for j, i in enumerate(ids)}
    miss = [i for i in ids0 if i not in pos]
    assert not miss, f"{name}: 우리 id {len(miss)}개 없음"
    x = x[[pos[i] for i in ids0]]
    fin = np.isfinite(x).all()
    if y is not None:
        y = np.asarray(y)[[pos[i] for i in ids0]]
        ymap = np.array([LABELS.index(labels[k]) for k in y])  # 원 파일의 y는 그 파일 라벨 순서 번호
        yok = (ymap == yt).mean()
    else:
        yok = float("nan")
    pred = x.argmax(1)
    ba = wba(yt, pred)
    fb = [wba(yt[fold == k], pred[fold == k]) for k in range(5)]
    print(f"{name:22s} 단독 BA {ba:.4f} | 공식 fold별 {' / '.join(f'{v:.4f}' for v in fb)} | 유한 {fin} | y 일치 {yok:.4f}")
    np.savez(OUT / f"{name}.npz", ids=ids0, oof=x, y=yt)
    return ba


g = np.load(DL / "oof_gemma4_run5a_5fold_aligned.npz", allow_pickle=False)
print(f"gemma npz: split={g['split']} fold_bas(파일 글)={g['fold_bas']}")
conv("G4_plain", g["ids"], g["labels"], g["oof_logits"])
conv("G4_cent", g["ids"], g["labels"], g["oof_cent"])
# 라벨 순서 점검: raw_head_order로 읽었다면?
conv("G4_plain_raworder?", g["ids"], g["raw_head_order"], g["oof_logits"])

s = np.load(DL / "stage1_10model_oof_bank.npz", allow_pickle=False)
for m in s["members"]:
    conv(f"bank_{m}", s["ids"], s["labels"], s[f"m_{m}"], s["y"])
conv("bank_meta_lr10", s["ids"], s["labels"], s["oof_meta_lr10"], s["y"])
meta = json.load(open(DL / "meta_lr10.json"))
print("meta_lr10.json oof_ba:", meta.get("oof_ba"))
