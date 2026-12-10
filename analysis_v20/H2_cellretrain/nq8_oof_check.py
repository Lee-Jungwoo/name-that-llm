"""v20-H2: native Q8 공개 OOF(oof_reference.npz)와 fold 나눔(split.json)을 우리 공식 fold와 견줌. CPU, 수 초.

입력: out/v20/H2/dl/nq8/ (lightningv08/ntl-olmo2-native24-final-inference-assets 안 ntl-native-q8-multidepth-fivefold-0679 의 작은 파일만)
출력: 표준 출력(로그로 남김), out/v20/H2/nq8_oof_plain.npz (ntl_eval.py 후보 꼴: ids, oof)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/eval"))
from ntl_eval import LABELS, wba  # noqa: E402

DL = ROOT / "out/v20/H2/dl/nq8"
R = "ntl-native-q8-multidepth-fivefold-0679"


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def main():
    train = pd.read_csv(ROOT / "data/name-that-llm/train.csv", dtype={"id": str})
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
    ids_v10 = v10["ids"].astype(str)
    print("train.csv rows", len(train), "| our ids same order as train.csv:", bool((train.id.values == ids_v10).all()))
    man = json.loads((DL / R / "manifest.json").read_text())
    cls = man["classes"]
    assert sorted(cls) == sorted(LABELS)
    perm_lab = [cls.index(l) for l in LABELS]  # native 열 -> 우리 LABELS 순서
    assert (train.id.values == ids_v10).all()
    our_fold = v4["fold"]
    y = np.array([LABELS.index(m) for m in train.model.values])
    nat_fold = -np.ones(len(train), int)
    tr_sizes = []
    for k in range(5):
        s = json.loads((DL / f"fold{k}" / R / f"fold{k}" / "split.json").read_text())
        v = np.asarray(s["validation_rows"])
        assert (nat_fold[v] == -1).all()
        nat_fold[v] = k
        tr_sizes.append(len(s["training_rows"]))
        assert len(set(s["training_rows"]) & set(s["validation_rows"])) == 0
        print(f"native fold{k}: train {len(s['training_rows'])} val {len(v)} official_oof_eligible {s['official_oof_eligible']} epochs {s['official_training_epochs']}")
    assert (nat_fold >= 0).all()
    ct = pd.crosstab(nat_fold, our_fold, rownames=["native"], colnames=["ours"])
    print("fold crosstab (native x ours):\n", ct.to_string())
    pid = train.prompt_id.values if "prompt_id" in train.columns else v4["prompt_id"]
    leak = sum(len(set(pid[nat_fold == a]) & set(pid[nat_fold == b])) for a in range(5) for b in range(a + 1, 5))
    print("prompts shared between native folds (0 = grouped by prompt):", leak)
    # 매핑이 순열이면 fold 번호만 다름
    perm = {a: int(ct.loc[a].idxmax()) for a in range(5)}
    same = all(ct.loc[a, perm[a]] == ct.loc[a].sum() for a in range(5))
    print("native fold -> our fold:", perm, "| identical partition:", same)
    z = np.load(DL / R / "oof_reference.npz", allow_pickle=False)
    plain, cent = z["plain"].astype(np.float64)[:, perm_lab], z["centered"].astype(np.float64)[:, perm_lab]
    assert (v4["y"] == y).all(), "y differs from oof_v4"
    for nm, lg in (("plain", plain), ("centered(raw)", cent)):
        pr = lg.argmax(1)
        print(f"OOF {nm}: BA {wba(y, pr):.4f} | per native fold " + " / ".join(f"{wba(y[nat_fold == k], pr[nat_fold == k]):.4f}" for k in range(5)))
    # calibration 상태로 A와 같은 꼴(native_q8.calibrate, 그룹 없음 = 전부 singleton → plain만)
    sc = []
    for k in range(5):
        st = json.loads((DL / "calibration" / R / "calibration" / f"fold{k}.json").read_text())["models"]["qwen8"]
        sc.append((st["plain_scale"], st["centered_scale"], st["selected_centered_weight"], st["centered_calibration_rows"], st["selected_inner_score"]))
        print(f"calib fold{k}: plain_scale {st['plain_scale']:.4f} centered_scale {st['centered_scale']:.4f} w {st['selected_centered_weight']} rows {st['centered_calibration_rows']} inner {st['selected_inner_score']:.4f}")
    out = ROOT / "out/v20/H2/nq8_oof_plain.npz"
    lp = np.zeros_like(plain)
    for k in range(5):
        m = nat_fold == k
        lp[m] = log_softmax(plain[m] * sc[k][0])
    np.savez(out, ids=train.id.values.astype(str), oof=lp, nat_fold=nat_fold)
    print("saved", out, lp.shape)


if __name__ == "__main__":
    main()
