#!/usr/bin/env python3
"""v21-H31 judge (fixed before results; see design.md 4).

usage: judge_h31.py <kernel out dir> [--selftest]
Gate 1 (time, R43): T4000(cfg) = t_load + 4000 * frac * s_row(cfg) <= 1260 s for the cheapest planned cfg.
Gate 2 (honest strength): 18-way BA of the prod readout (mix mode raw readout) on E (pool rows) >= 0.35.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

FRAC = {'m<0.3': 0.3075, 'm<0.1': 0.1160}   # A_w top-2 margin shares on train 2,699 (design.md 4)
LIMIT_S = 0.35 * 3600
BA_MIN = 0.35


def prod_readout(out):
    raw = out[..., 1:].mean(-1)
    return raw / raw.sum(1, keepdims=True)


def judge(d, s, logtxt):
    res = {}
    m = re.search(r'R75 unpatched Scorer: (.*)', logtxt)
    res['R75_unpatched'] = m.group(1).strip() if m else 'line missing'
    res['R76_head_files'] = re.findall(r'R76 head files: (.*)', logtxt)
    s_full = s['t_full'] / max(1, s['n_full'])
    s_lite = s['t_lite'] / max(1, s['n_lite'])
    res['s_row_full18'] = s_full
    res['s_row_lite6'] = s_lite
    res['t_load'] = s['t_load']
    T = {}
    for mode, sr in (('lite6', s_lite), ('full18', s_full)):
        T[f'{mode}@all'] = s['t_load'] + 4000 * sr
        for k, f in FRAC.items():
            T[f'{mode}@{k}'] = s['t_load'] + 4000 * f * sr
    res['T4000_s'] = {k: round(v) for k, v in T.items()}
    planned = {k: v for k, v in T.items() if '@m<' in k}
    best = min(planned, key=planned.get)
    res['gate1'] = dict(best_cfg=best, T4000_h=round(planned[best] / 3600, 3), limit_h=0.35, PASS=bool(planned[best] <= LIMIT_S))
    out, done, y, split = d['out'], d['done'].astype(bool), d['y'].astype(int), d['split'].astype(int)
    P = prod_readout(out)
    for nm, sp in (('E_pool', 0), ('T_train_insample', 1)):
        r = done & (split == sp)
        res[f'BA_prod_{nm}'] = float(balanced_accuracy_score(y[r], P[r].argmax(1))) if r.sum() else float('nan')
        res[f'BA_meanlp_{nm}'] = float(balanced_accuracy_score(y[r], out[r, :, 0].argmax(1))) if r.sum() else float('nan')
        res[f'n_{nm}'] = int(r.sum())
    res['gate2'] = dict(BA_prod_E=res['BA_prod_E_pool'], min=BA_MIN, PASS=bool(res['BA_prod_E_pool'] >= BA_MIN))
    res['lite_vs_full_maxabs'] = s.get('lite_vs_full_maxabs')
    if not res['gate1']['PASS']:
        v = 'FAIL(시간): 붙은 ATLAS 켜기 닫음'
    elif not res['gate2']['PASS']:
        v = 'FAIL(정직 단독 약함)'
    else:
        v = '미결: 2단계(정직 18-way Δ, 풀 행 + L24 세 칸 대리) 결정 요청'
    res['verdict'] = v
    return res


def selftest():
    rs = np.random.RandomState(0)
    n = 360
    y = np.r_[np.repeat(np.arange(18), 10), np.repeat(np.arange(18), 10)]
    out = rs.rand(n, 18, 5).astype(np.float32)
    out[np.arange(n), y, 1:] += 5.0           # leak: readout = y
    d = dict(out=out, done=np.ones(n, bool), y=y, split=np.r_[np.zeros(180), np.ones(180)])
    s = dict(t_full=360 * 2.0, n_full=360, t_lite=180 * 0.6, n_lite=180, t_load=120)
    r = judge(d, s, 'R75 unpatched Scorer: KeyError(\'config\') -> x\n')
    assert r['BA_prod_E_pool'] == 1.0 and r['gate2']['PASS']
    assert abs(r['T4000_s']['lite6@m<0.1'] - (120 + 4000 * 0.116 * 0.6)) < 1
    assert r['gate1']['PASS'] and r['gate1']['best_cfg'] == 'lite6@m<0.1'
    s2 = dict(s, t_lite=180 * 5.0, t_full=360 * 15.0)
    r2 = judge(d, s2, '')
    assert not r2['gate1']['PASS'] and r2['verdict'].startswith('FAIL(시간)')
    out2 = rs.rand(n, 18, 5).astype(np.float32)
    r3 = judge(dict(d, out=out2), s, '')
    assert not r3['gate2']['PASS'], r3['BA_prod_E_pool']
    print('selftest ok', r['T4000_s'], round(r3['BA_prod_E_pool'], 3))


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        selftest()
        sys.exit(0)
    k = Path(sys.argv[1])
    d = dict(np.load(k / 'h31/atlas_p0.npz', allow_pickle=False)) if (k / 'h31/atlas_p0.npz').exists() else dict(np.load(k / 'atlas_p0.npz'))
    sp = k / 'h31/h31_summary.json'
    s = json.load(open(sp if sp.exists() else k / 'h31_summary.json'))
    logs = list(k.glob('*.log'))
    txt = ''
    if logs:
        raw = logs[0].read_text(errors='replace')
        try:
            txt = ''.join(x.get('data', '') for x in json.loads(raw))
        except Exception:
            txt = raw
    r = judge(d, s, txt)
    print(json.dumps(r, indent=1, ensure_ascii=False))
