"""v21-H54 Cq 바탕(R78, H49 weight_h49.py 줄 그대로): Bn = log_softmax(B/3), Cq = Bn + 1.2·q38r4·[Bn 1·2위 차 낮은 25 %]."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / 'analysis_v21/H24_colab'))
import atlas_base as AB  # noqa: E402


def load():
    b = AB.base(); J, LABELS = b['J'], b['LABELS']; Bn = J.lsm(b['B'] / 3.0)
    z = np.load(ROOT / 'out/v21/H34/dl/code/oof__q38r4__oof.npz', allow_pickle=False); lab = [str(x) for x in z['labels']]
    Q = J.lsm(z['lp'][:, [lab.index(l) for l in LABELS]].astype(np.float64))
    s = np.sort(Bn, 1); mg = s[:, -1] - s[:, -2]; sel = mg <= np.quantile(mg, 0.25)
    Cq = Bn + 1.2 * Q * sel[:, None]
    assert abs(b['wba'](b['y'], Cq.argmax(1)) - 0.7302) <= 0.0005
    return dict(b, Bn=Bn, Q=Q, Cq=Cq)
