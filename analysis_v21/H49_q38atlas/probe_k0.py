"""v21-H49 K0 코드 일치 탐침(R55): weight_h49.nested를 BQ 바탕 · 격자 0.1로 돌려 judge_atlas(H24 52b1226) 값과 같은지."""
import runpy, sys, io, contextlib
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
ns = runpy.run_path(str(H / 'weight_h49.py'), run_name='probe')
ns['GRID'][:] = 0  # placeholder to keep name
g = np.round(np.arange(0, 2.01, 0.1), 2)
ns['nested'].__globals__['GRID'] = g
BQ = ns['b']['BQ']; J = ns['J']; y = ns['y']; G = ns['G']
r_g, ok_g = ns['pick'](BQ, 'gpt'); r_c, ok_c = ns['pick'](BQ, 'claude')
print('rows same as H24 rows_*:', np.array_equal(r_g, np.load(ns['AB'].OUT / 'rows_gpt.npy')), np.array_equal(r_c, np.load(ns['AB'].OUT / 'rows_claude.npy')), int(ok_g.sum()), int(ok_c.sum()))
o, ws, info = ns['nested'](BQ)
r = J.paired(y, BQ.argmax(1), o.argmax(1), G, np.random.RandomState(0))
print('K0 BQ grid 0.1: Δ %+.4f %s 고침 %d / 망침 %d | w %s' % (r['delta'], r['ci95'], r['fix'], r['brk'], ws))
print('judge_atlas: Δ +0.0089 [0.0023, 0.0152] 고침 50 / 망침 26 | w GPT [0.9, 1.2, 1.4, 1.0, 1.0] Claude [0.4, 0.3, 0.3, 0.7, 0.3]')
