#!/usr/bin/env python3
"""v21-H31-B2 (S1 06:5x, R1B-02 = 같은 결투): ATLAS 4B 쌍 결투를 H34 틀 바탕 셋 위에서 잽니다(design 8절, 결과 전).

바탕: (i) q38r4_oof 단독(공개 재현 틀, 보정만 B0 nested), (ii) H34 B(S0 w321 + nq8 + PB-115 mt_lr, BA 0.7109),
(iii) B + q38r4_oof(H34 nested 몫). 규칙 상수 고정(kirilltym atlas_rules: 0.40 · 1.75 · ±8 · GLM/GPT/Kimi 뺌 · can_write).

    PYTHONPATH=<tokenizers> OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -W ignore analysis_v21/H31_atlas/duel_h34frame.py
"""
import contextlib
import io
import json
import runpy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'ext_kt'))
ATLAS_DIR = ROOT / 'out/v21/H31/atlas4b'
TOK_DIR = Path('/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen3-8B-Base/snapshots/49e3418fbbbca6ecbdf9608b4d22e5a407081db4')

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    ns = runpy.run_path(str(ROOT / 'analysis_v21/H34_r3readers/measure_h34.py'))
B, M, nested, J, y, G, allr, fold, tr = ns['B'], ns['M'], ns['nested'], ns['J'], ns['y'], ns['G'], ns['allr'], ns['fold'], ns['tr']
LAB = list(ns['LABELS'])
Bq, wq = nested(B, M['q38r4_oof'], allr)

from atlas_rules import CLIP, MAX_GAP, WEIGHT, compare, fit_pairs, read_train  # noqa: E402
from kimi_plan import can_write  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

cfg = json.loads((ATLAS_DIR / 'atlas_config.json').read_text())
labels = sorted(cfg['labels'])
train, ll, ans = read_train(ROOT / 'data/name-that-llm/train.csv', ATLAS_DIR / 'oof_all.parquet', labels, cfg['labels'])
assert (train.id.astype(str).values == tr.id.astype(str).values).all()
ll = ll[:, [labels.index(l) for l in LAB]]
tok = Tokenizer.from_file(str(TOK_DIR / 'tokenizer.json'))
lengths = np.array([min(len(t.ids) + 1, cfg['max_len']) for t in tok.encode_batch(train.text.tolist(), add_special_tokens=False)])
skip = np.array([c.startswith(('glm-', 'gpt-')) or c == 'kimi-k3' for c in LAB])
n = len(y)


def duel(base, rs):
    old = base.argmax(1)
    order = np.argsort(-base, 1, kind='stable')[:, :2]
    a, b = order.T
    gap = base[np.arange(n), a] - base[np.arange(n), b]
    use = ~skip[a] & ~skip[b] & (gap < MAX_GAP)
    rows = np.array([i for i in np.flatnonzero(use) if can_write(LAB[b[i]], train.text.iloc[i])], dtype=np.int64)
    pairs = order[rows]
    d = np.full(len(rows), np.nan)
    for j in range(5):
        fit = fold != j
        pos = fold[rows] == j
        prm = fit_pairs(ll[fit], y[fit], lengths[fit])
        d[pos] = compare(prm, pairs[pos], lengths[rows[pos]], ll[rows[pos][:, None], pairs[pos]])
    assert np.isfinite(d).all()
    new = old.copy()
    ch = gap[rows] - WEIGHT * d < 0
    new[rows[ch]] = pairs[ch, 1]
    tgt = y[rows]
    hw, hr = tgt == pairs[:, 0], tgt == pairs[:, 1]
    p = J.paired(y, old, new, G, rs)
    gates = dict(delta_ge_2sd=p['delta'] >= p['two_sd'], ci_low_gt0=p['ci95'][0] > 0, fix_ge_1p5_brk=p['fix'] >= 1.5 * p['brk'],
                 runner_share_ge_030=hr.sum() / max(1, len(rows)) >= 0.30)
    out = dict(n_pairs=int(len(rows)), winner_right=int(hw.sum()), runner_right=int(hr.sum()), neither=int((~hw & ~hr).sum()),
               runner_share_all=round(float(hr.sum() / max(1, len(rows))), 4), runner_share_wrong=round(float(hr.sum() / max(1, (~hw).sum())), 4),
               gap_median=round(float(np.median(gap)), 3), **p, gates={k: bool(v) for k, v in gates.items()})
    out['verdict'] = 'PASS' if all(gates.values()) else ('묶음' if p['delta'] > 0 else 'FAIL')
    return out


res = dict(rule=dict(weight=WEIGHT, max_gap=MAX_GAP, clip=CLIP, calib='B0 fold nested'), wq=wq,
           ba=dict(q38r4=round(J.wba(y, M['q38r4_oof'].argmax(1)), 4), B=round(J.wba(y, B.argmax(1)), 4), Bq=round(J.wba(y, Bq.argmax(1)), 4)))
for name, base in (('q38r4_alone', M['q38r4_oof']), ('B', B), ('B_plus_q38r4', Bq)):
    res[name] = duel(base, np.random.RandomState(0))
print(json.dumps(res, indent=1, ensure_ascii=False, default=float))
json.dump(res, open(HERE / 'logs/duel_h34frame.json', 'w'), indent=1, ensure_ascii=False, default=float)
