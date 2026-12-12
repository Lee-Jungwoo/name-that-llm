"""진단(R55 K0류 코드 일치 탐침, 판정 문턱 안 바꿈): lumibee paired 61열이 몇 토큰 캡으로 만든 것인지 — teddy 흔적 캡 160 · 256 · 384와 열별 상관."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from p0a import X_teddy, X_lumibee, corr_cols, load_base, OUT
tr, *_ = load_base(); L = X_lumibee(tr); res = {}
for cap in (160, 256, 384):
    r = corr_cols(X_teddy(cap, tr)[:, 54:], L[:, 54:]); res[cap] = dict(min=round(float(r.min()), 5), median=round(float(np.median(r)), 5), n_below_098=int((r < 0.98).sum()), n_ge_0999=int((r >= 0.999).sum()))
print(json.dumps(res)); json.dump(res, open(OUT / 'diag_lumibee_cap.json', 'w'))
