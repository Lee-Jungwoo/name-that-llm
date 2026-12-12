"""R75 켜짐 점검: leeyang1 _family_crowding(4σ 띠 · 여유 0.60 · 상한 4 %)이 A 근사 OOF 2,699행(test 꼴 한 묶음)에서 몇 행을 바꾸는지. 성능 판정 아님."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.special import softmax
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm'))
from judge_h20 import load_base, LABELS  # noqa
FAM = {'gemini_flash': ['gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash'], 'claude': ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5']}
tr, L, y, fold = load_base(); labs = np.array(LABELS)[L.argmax(1)]; out = {}
for name, fam in FAM.items():
    idx = [LABELS.index(c) for c in fam]; sel = np.flatnonzero(np.isin(labs, fam)); n, k = len(sel), len(fam)
    P = softmax(L[sel][:, idx], 1); target = n / k; sd = np.sqrt(n * (1 / k) * (1 - 1 / k)); exp_ = P.sum(0)
    resid = np.sign(exp_ - target) * np.maximum(0, np.abs(exp_ - target) - 4 * sd)
    out[name] = dict(n=int(n), expected=[round(float(v), 1) for v in exp_], band_4sd=round(float(4 * sd), 1), target=round(target, 1), nonzero_shift=int((resid != 0).sum()))
print(json.dumps(out)); json.dump(out, open(ROOT / 'analysis_v21/H29_pubdiff/logs/r75_famcrowd.json', 'w'))
