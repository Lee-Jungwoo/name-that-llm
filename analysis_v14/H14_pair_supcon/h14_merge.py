"""실험 14-H14 본 단계: 군마다 fold 결과를 OOF 하나로 합칩니다 (design 3.3·3.6절). CPU만, 몇 초.

입력(읽기만): out/v14/H14/p0/h14_<군>_fold0.npz (P0 커널, fold 0), out/v14/H14/a/·b/ h14_<군>_fold{1..4}.npz (본 단계 커널 A·B),
             out/v14/H14/a/h14_H14_42_full.npz (full test 로짓).
출력: out/v14/H14/<군>/ntl_lora_v14h14_<군>_oof.npz (키 oof, y, fold, ids, 있으면 test·test_ids), out/v14/H14/merge.json
      (군·fold별 원본 파일 md5, 코사인 간격 = 노트북 h14_cos_gap과 같은 식, LoRA 단독 BA).
점검: 군마다 fold 0~4가 모두 있고 각 fold 행 위치 = analysis_v4/oof_v4.npz fold, ids·y = analysis_v10, 2,699행을 한 번씩 채움.
사용: .venv/bin/python -I -W ignore analysis_v14/H14_pair_supcon/h14_merge.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score as bas

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out/v14/H14"
GROUPS = {"C0_42": OUT / "a", "H14_42": OUT / "a", "H14_43": OUT / "b"}
FULL = {"H14_42": OUT / "a/h14_H14_42_full.npz"}


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def cos_gap(feats, prompt, label):
    u = feats.astype(np.float32)
    u = u / np.clip(np.linalg.norm(u, axis=1, keepdims=True), 1e-12, None)
    c = u @ u.T
    prompt, label = np.asarray(prompt), np.asarray(label)  # pandas 3의 Arrow 배열도 numpy 배열로
    sp, sl = prompt[:, None] == prompt[None, :], label[:, None] == label[None, :]
    a, b = float(c[sp & ~sl].mean()), float(c[sl & ~sp].mean())
    return dict(same_prompt=a, same_label=b, gap=a - b)


def main():
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
    y, fold, pid, ids = v4["y"], v4["fold"], v4["prompt_id"], v10["ids"].astype(str)
    assert (v10["y"] == y).all()
    rep = {}
    for g, d in GROUPS.items():
        oof = np.full((len(y), 18), np.nan, dtype=np.float32)
        rep[g] = dict(files={}, gap={}, ba={})
        for k in range(5):
            f = (OUT / "p0" if k == 0 else d) / f"h14_{g}_fold{k}.npz"
            assert f.exists(), f"{f} 없음"
            z = np.load(f)
            rows = np.where(fold == k)[0]
            assert (z["idx"] == rows).all() and (z["ids"] == ids[rows]).all() and (z["y"] == y[rows]).all() and int(z["fold"]) == k, f
            assert np.isnan(oof[rows]).all()
            oof[rows] = z["logits"]
            rep[g]["files"][k] = dict(path=str(f.relative_to(ROOT)), md5=md5(f))
            rep[g]["ba"][k] = float(bas(y[rows], z["logits"].argmax(1)))
            if "feats" in z.files:
                rep[g]["gap"][k] = cos_gap(z["feats"], pid[rows], y[rows])
        assert np.isfinite(oof).all(), g
        extra = {}
        if g in FULL:
            zf = np.load(FULL[g])
            extra = dict(test=zf["test"], test_ids=zf["test_ids"])
            rep[g]["files"]["full"] = dict(path=str(FULL[g].relative_to(ROOT)), md5=md5(FULL[g]))
        (OUT / g).mkdir(exist_ok=True)
        dst = OUT / g / f"ntl_lora_v14h14_{g}_oof.npz"
        np.savez(dst, oof=oof, y=y, fold=fold, ids=ids.astype("U"), **extra)
        rep[g]["oof"] = dict(path=str(dst.relative_to(ROOT)), md5=md5(dst), ba=float(bas(y, oof.argmax(1))))
        print(f"{g}: {dst.relative_to(ROOT)} | LoRA 단독 OOF BA {rep[g]['oof']['ba']:.4f} | fold별 BA "
              + ", ".join(f"{k} {v:.4f}" for k, v in rep[g]["ba"].items()) + " | 코사인 간격 "
              + ", ".join(f"{k} {v['gap']:+.4f}" for k, v in rep[g]["gap"].items()) + (" | test " + str(extra["test"].shape) if extra else ""))
    json.dump(rep, open(OUT / "merge.json", "w"), indent=1)
    print("### H14 merge 끝")


if __name__ == "__main__":
    sys.exit(main())
