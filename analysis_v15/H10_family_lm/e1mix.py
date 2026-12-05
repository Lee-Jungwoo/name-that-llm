"""v15-H10 4장 함께 보고: E1 판독기 앙상블(4B v9 + H3m 두 시드 평균, 각자 ntl_eval best_t 온도의 log 확률을 0.5 / 0.5로 평균해 다시 정규화) OOF를
후보 npz로 저장합니다(ntl_eval --cand E1mix=... --mode replace --slot lora 로 씀). CPU, 몇 초.
사용: .venv/bin/python -I -W ignore analysis_v15/H10_family_lm/e1mix.py [출력 npz]
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/eval"))
import ntl_eval as E  # noqa: E402

out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "out/v15/H10/cand/E1mix.npz")
out.parent.mkdir(parents=True, exist_ok=True)
B = E.Base()
h = np.load(ROOT / "out/v15/H3/s1042/oof_mean2.npz")
assert (h["ids"].astype(str) == B.ids.astype(str)).all() and (h["y"] == B.y).all()
r4, rh = B.raw["lora"], h["oof"].astype(np.float64)
t4, th = B.best_t(r4), B.best_t(rh)
mix = E.lsm(0.5 * E.lsm(r4, t4) + 0.5 * E.lsm(rh, th))
ba = lambda p: E.wba(B.y, p.argmax(1))
print(f"E1mix: 4B v9 T {t4} 단독 {ba(r4):.4f} | H3m 두 시드 평균 T {th} 단독 {ba(rh):.4f} | 0.5/0.5 섞음 단독 {ba(mix):.4f}")
np.savez(out, oof=mix, ids=B.ids, y=B.y, fold=B.fold)
print(f"저장 {out}")
