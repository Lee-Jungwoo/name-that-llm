"""v20-H18 판정(design 9ce1e92 4장): 주 줄 = H16 judge_h16.py q8v5(공개 B0 OOF 0.6142 대비 단독 BA Δ, ntl_eval Base.delta 프롬프트 paired bootstrap; 같은 문턱)를
그대로 부르고 이름만 v20-H18로 찍음. 덧붙임(판정 밖, 데이터 양 효과): --h16 <H16 q8v5 OOF npz>가 있으면 H18 vs H16 Δ(같은 Base.delta, 둘 다 있는 행).
    .venv/bin/python -I analysis_v20/H18_newdata/judge_h18.py <astyle_q8v5.npz|oof.npz> [--kind astyle|tpu] [--vs <other kind npz>] [--h16 <npz> --h16-kind astyle|tpu]
"""
import argparse, subprocess, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(); ap.add_argument('oof'); ap.add_argument('--kind', choices=['astyle', 'tpu'], default='astyle'); ap.add_argument('--vs', default='')
ap.add_argument('--h16', default=''); ap.add_argument('--h16-kind', choices=['astyle', 'tpu'], default='astyle'); a = ap.parse_args()
cmd = [sys.executable, '-I', str(ROOT / 'analysis_v20/H16_tpuws/judge_h16.py'), 'q8v5', a.oof, '--kind', a.kind] + (['--vs', a.vs] if a.vs else [])
r = subprocess.run(cmd, capture_output=True, text=True); print(r.stdout.replace('v20-H16 q8v5', 'v20-H18 q8v5 (추가 행 = adisak 새 데이터)').replace('규칙(design 6장)', '규칙(H18 design 4장 = H16 6장 문턱)'), end=''); print(r.stderr, end='', file=sys.stderr)
if r.returncode: sys.exit(r.returncode)
if a.h16:
    sys.path.insert(0, str(ROOT / 'tools/eval')); import ntl_eval as E
    B = E.Base(); pos = {i: j for j, i in enumerate(B.ids)}
    def load(path, kind):
        z = dict(np.load(path, allow_pickle=False)); ids = np.asarray(z['ids']).astype(str); labs = list(z['labels']); perm = [labs.index(l) for l in E.LABELS]
        idx = np.array([pos[i] for i in ids]); L = z['lp'] if kind == 'astyle' else z['G']
        G = np.full((B.n, E.K), np.nan); G[idx] = L[:, perm]; hv = np.zeros(B.n, bool); hv[idx] = z['have']; return G, hv & np.isfinite(G).all(1)
    g18, h18 = load(a.oof, a.kind); g16, h16 = load(a.h16, a.h16_kind); m = h18 & h16; rows = np.where(m)[0]
    p18, p16 = np.nan_to_num(g18).argmax(1), np.nan_to_num(g16).argmax(1); y = B.y
    d, lo, hi, p = B.delta(p18, p16, rows=rows if len(rows) < B.n else None)
    print(f'덧붙임(판정 밖, 데이터 양 효과): H18 {E.wba(y[m], p18[m]):.4f} vs H16 q8v5(추가 5,004행) {E.wba(y[m], p16[m]):.4f} on {m.sum()} rows: '
          f'Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | 고침 {int(((p16 != y) & (p18 == y) & m).sum())} / 망침 {int(((p16 == y) & (p18 != y) & m).sum())}')
