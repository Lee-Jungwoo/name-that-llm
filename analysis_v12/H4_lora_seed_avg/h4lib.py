"""실험 12-H4 공통 함수 (design.md 4.1). h4_eval.py와 sim_h4.py가 함께 씁니다.

블렌드·게이트·온도는 analysis_v12/H1_blend_w/h1lib.py를 import해서 씁니다(고치지 않음).
여기에는 시드 OOF 읽기와 LoRA 점수 평균만 있습니다.

평균 LoRA 점수 (design 4.1 AVG3 = (lsm(v9) + lsm(s43) + lsm(s44)) / 3, lsm = 온도 1의 log_softmax):
  avg_lsm(base, [s43, s44]) = base + Σ_k (lsm(s_k) − lsm(base)) / 3
  = (lsm(base) + lsm(s43) + lsm(s44)) / 3 + (base − lsm(base)).  뒤 항은 행마다 상수(logsumexp(base))입니다.
  분기 온도·블렌드·게이트는 모두 lsm(s / T)를 거치므로 행 상수는 결과를 바꾸지 않습니다(설계 4.1의 "행마다 상수만 다른 로짓").
  이렇게 쓰면 s43 = s44 = base일 때 결과가 base와 비트까지 같아(R2), BASE와 같은 float32 계산 경로를 탑니다.
  계산은 float64로 하고 마지막에 BASE 로짓과 같은 float32로 돌립니다. h4_eval.py는 float64 직접 평균과의 차이도 참고로 출력합니다.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "H1_blend_w"))
from h1lib import ROOT  # noqa: E402

H4OUT = ROOT / "out/v12/H4"
SEEDS = (43, 44)
V9C_PATH = ROOT / "out/v9/ntl_lora_v9_oof.npz"


def seed_path(seed):
    return H4OUT / f"s{seed}/ntl_lora_v12h4_s{seed}_oof.npz"


def lsm64(x):
    x = np.asarray(x, dtype=np.float64)
    return x - logsumexp(x, axis=1, keepdims=True)


def avg_lsm(base, others):
    """base와 others의 온도 1 log 확률 평균 (+ base의 행 상수). others가 모두 base와 같으면 base를 그대로 돌려줌."""
    lb = lsm64(base)
    d = sum(lsm64(o) - lb for o in others) / (len(others) + 1)
    return (np.asarray(base, dtype=np.float64) + d).astype(np.asarray(base).dtype)


def avg_lsm_direct(arrs):
    """참고: 설계 식 그대로의 float64 평균 (Σ lsm(s_k)) / n."""
    return sum(lsm64(a) for a in arrs) / len(arrs)


def load_seed_oof(path, D):
    """시드 OOF npz를 읽고 T6(fold·y·ids가 analysis_v4·v10과 같음)을 확인합니다. (로짓, 점검 문자열)을 돌려줍니다."""
    z = np.load(path)
    keys = sorted(z.files)
    assert {"oof", "y", "fold", "ids"} <= set(keys), f"{path}: 키 {keys}"
    oof = z["oof"]
    assert oof.shape == (len(D["y"]), 18), f"{path}: 모양 {oof.shape}"
    same = dict(ids=bool((z["ids"].astype(str) == D["ids"].astype(str)).all()), y=bool((z["y"] == D["y"]).all()),
                fold=bool((z["fold"] == D["fold"]).all()))
    assert all(same.values()), f"{path}: T6 어긋남 {same}"
    assert np.isfinite(oof).all(), f"{path}: 비정상 로짓"
    return oof, f"키 {keys}, 모양 {oof.shape} {oof.dtype}, ids·y·fold가 analysis_v10·v4와 같음 {same}"
