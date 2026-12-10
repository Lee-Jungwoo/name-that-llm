"""v20-H4 참고(판정 아님): 문턱이 잡음에 비해 얼마나 빡빡한지. 공개 fold k OOF를 prompt 묶음 단위로 bootstrap(200회)해 원본과 견줌 → 문턱을 넘는 비율.
문턱은 design.md(763cbc3) 그대로, 이 결과로 고치지 않음(R55)."""
import json, runpy
from pathlib import Path
import numpy as np
G = runpy.run_path(str(Path(__file__).resolve().parent / 'dist_guard.py'))
pid = G['prompt_ids']()
rng = np.random.default_rng(0)
for k in range(5):
    o = G['public_as_ours'](k)
    st = G['load_calib'](G['PUB'], k)['models']['qwen8']
    g = pid[o['rows']]
    rel, _ = G['relative'](o['centered'], o['centered_bias'], g)
    P = {'plain': G['probs'](o['plain'], st['plain_scale']), 'centered': G['probs'](rel, st['centered_scale'])}
    ug = np.unique(g)
    idx = {u: np.where(g == u)[0] for u in ug}
    for name, p in P.items():
        sp = G['stats'](p)
        dm, rr, dc, fail = [], [], [], 0
        for _ in range(200):
            b = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
            c = G['compare'](G['stats'](p[b]), sp)
            dm.append(abs(c['dm'])); rr.append(c['ratio']); dc.append(c['dc_max']); fail += not c['all']
        rr = np.array(rr)
        print(f'fold{k} {name:8s}: |Δm| p95 {np.percentile(dm, 95):.4f} | gap ratio p2.5–p97.5 ' +
              ' '.join(f'{np.percentile(rr[:, i], 2.5):.3f}–{np.percentile(rr[:, i], 97.5):.3f}' for i in range(3)) +
              f' | max|Δc| p95 {np.percentile(dc, 95):.4f} | bootstrap copies over threshold {fail}/200')
