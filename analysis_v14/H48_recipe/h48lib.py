"""v14-H48 공용: P1 5-fold OOF 만들기 (fold 0 = P0 실행분, fold 1~4 = P1 실행분, 같은 노트북 코드·같은 Colab 플랫폼).

h48_eval.py와 sim_h48.py가 import합니다(읽기만). 노트북 산출 npz(ntl_lora_<tag>_oof.npz)는 돌린 fold의 행만 값이 있고 나머지 행은 0입니다.
"""
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out/v14/H48"
TAGS = {"H48_42": "v14h48_42", "H48_43": "v14h48_43", "C0_42": "v14h48c0_42", "C0_43": "v14h48c0_43"}


def _load(path, D, folds_expected):
    z = np.load(path)
    fold = D["fold"]
    t9 = dict(fold=bool((z["fold"] == fold).all()), y=bool((z["y"] == D["y"]).all()), ids=bool((z["ids"].astype(str) == D["ids"].astype(str)).all()))
    assert all(t9.values()), f"{path}: T9 어긋남 {t9}"
    oof = z["oof"]
    assert oof.shape == (len(D["y"]), 18) and np.isfinite(oof).all(), f"{path}: 모양 {oof.shape} 또는 비정상 로짓"
    nz = np.abs(oof).sum(1) > 0
    have = np.isin(fold, folds_expected)
    assert nz[have].all(), f"{path}: fold {folds_expected} 행에 값이 없습니다."
    return z, t9, time.strftime("%F %T", time.localtime(Path(path).stat().st_mtime))


def combine_oof(group, D, p0_dir=OUT / "p0", p1_dir=OUT / "p1"):
    """group의 5-fold OOF(2,699 × 18). fold 0 행 = P0 npz, fold 1~4 행 = P1 npz. (oof, test 또는 None, 정보 문자열)을 돌려줍니다."""
    tag = TAGS[group]
    z0, t0, m0 = _load(Path(p0_dir) / f"ntl_lora_{tag}_oof.npz", D, [0])
    z1, t1, m1 = _load(Path(p1_dir) / f"ntl_lora_{tag}_oof.npz", D, [1, 2, 3, 4])
    fold = D["fold"]
    oof = np.where((fold == 0)[:, None], z0["oof"], z1["oof"]).astype(np.float32)
    test = z1["test"] if "test" in z1.files else None
    info = f"fold 0 = P0 {tag} ({m0}), fold 1~4 = P1 {tag} ({m1}) | T9 {t0['fold'] and t0['y'] and t0['ids'] and t1['fold'] and t1['y'] and t1['ids']}"
    return oof, test, info
