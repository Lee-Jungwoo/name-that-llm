"""v21-H40 P0 (design.md, 결과 전 고정). V1 GLM 토큰 흔적(teddy 160캡)에서 새 요약 열 → A 115열 머리 대리.
  python p0.py feats            # logs/feats_W.npy (48열) · logs/feats_Ghi.npy · logs/feats_Glo.npy (30열)
  python p0.py arm <name>       # logs/ll_<name>.npy  (lum, W, Wsh, Ghi, Glo, Gsh, WG)
  python p0.py judge            # logs/judge.json · logs/verdict_line.txt
H38 p0a.py(design 244e218)의 대리 틀을 그대로 씀: A 근사 OOF mean3 · B0 5 fold · A fit_and_predict_pb115 머리 · compute_hybrid_delta.
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H38_v1cap'))
import p0a  # noqa: E402  (load_base · paired · LABELS · vs · traces · X_lumibee · X_teddy · update)
from threadpoolctl import threadpool_limits  # noqa: E402
OUT = ROOT / 'analysis_v21/H40_tokentrace/logs'
CAP = 160  # A 셀 30 · 31 --max-text-tokens
KQ = np.linspace(0.02, 0.98, 9)  # witness 매듭 9개 → 램프 8개


def tok_arrays(s):
    lp, h, m2, rk = (s[:, i].astype(np.float64) for i in range(4))
    z = (lp + h) / np.sqrt(np.maximum(m2 - h * h, 1e-9))
    return lp, h, z, rk


def ramps(x, q):
    """단조 조각 선형(I-스플라인 1차) 기저 8개의 글 평균."""
    return np.clip((x[:, None] - q[None, :-1]) / np.maximum(q[1:] - q[:-1], 1e-9)[None, :], 0, 1).mean(0)


def feats():
    tr, *_ = p0a.load_base(); fl, gl = p0a.traces(CAP, tr.id.astype(str).values)
    # 매듭: train 전체 토큰(라벨 없이)의 분위수. test에서도 같은 고정 매듭을 씀.
    pool = {k: [] for k in ('lpf', 'lpg', 'zf', 'zg', 'dlp', 'dz')}
    for sf, sg in zip(fl, gl):
        n = min(len(sf), len(sg)); a, b = tok_arrays(sf[:n]), tok_arrays(sg[:n])
        for k, v in zip(pool, (a[0], b[0], a[2], b[2], a[0] - b[0], a[2] - b[2])): pool[k].append(v)
    knots = {k: np.quantile(np.concatenate(v), KQ) for k, v in pool.items()}
    W = np.array([np.concatenate([ramps(pool[k][i], knots[k]) for k in pool]) for i in range(len(fl))])
    json.dump({k: v.round(5).tolist() for k, v in knots.items()}, open(OUT / 'witness_knots.json', 'w'))
    G = {'hi': [], 'lo': []}
    for sf, sg in zip(fl, gl):
        n = min(len(sf), len(sg)); lpf, hf, zf, rkf = tok_arrays(sf[:n]); lpg, hg, zg, rkg = tok_arrays(sg[:n])
        dlp, dz, hm = lpf - lpg, zf - zg, 0.5 * (hf + hg)
        u = (np.arange(n) + 0.5) / n; b5 = np.minimum((u * 5).astype(int), 4)
        traj = [np.maximum(dlp[b5 == j], 0).mean() if (b5 == j).any() else 0.0 for j in range(5)]
        traj += [np.maximum(-dlp[b5 == j], 0).mean() if (b5 == j).any() else 0.0 for j in range(5)]
        traj += [float(np.polyfit(u, dlp, 1)[0]) if n >= 3 else 0.0]

        def uid(x):
            if n < 4 or x.var() < 1e-12: return [0.0, 0.0]
            loc = np.mean([x[i:i + 8].var() for i in range(0, max(n - 7, 1), 4)])
            return [float(np.diff(x).var() / (2 * x.var())), float(loc / x.var())]
        uids = uid(lpf) + uid(lpg) + uid(dlp)[:1]
        for side in ('hi', 'lo'):
            row = []
            for lp, h, z, rk in ((lpf, hf, zf, rkf), (lpg, hg, zg, rkg)):
                sel = h >= np.quantile(h, 0.8) if side == 'hi' else h <= np.quantile(h, 0.2)
                rest = ~sel if (~sel).any() else sel
                row += [lp[sel].mean(), z[sel].mean(), (rk[sel] == 0).mean(), lp[sel].mean() - lp[rest].mean()]
            sel = hm >= np.quantile(hm, 0.8) if side == 'hi' else hm <= np.quantile(hm, 0.2)
            lo50 = hm <= np.quantile(hm, 0.5) if side == 'hi' else hm >= np.quantile(hm, 0.5)
            d = dlp[sel]; sq = np.sqrt(len(d))
            row += [d.mean(), d.std(), d.mean() * sq / (d.std() + 1e-6), (d > 0).mean(), d.mean() - dlp[lo50].mean(), dz[sel].mean()]
            G[side].append(row + traj + uids)
    np.save(OUT / 'feats_W.npy', W)
    for side in G:
        a = np.array(G[side], float); assert a.shape[1] == 30 and np.isfinite(a).all(); np.save(OUT / f'feats_G{side}.npy', a)
    assert np.isfinite(W).all(); print('W', W.shape, 'G', np.array(G['hi']).shape)


def arm(name):
    tr, logA, y, fold = p0a.load_base(); n = len(y)
    Lf, Lr = p0a.X_lumibee(tr), p0a.X_teddy(CAP, tr)  # 맞춤 = A 꼴(lumibee), 읽기 = test 꼴(160캡)
    perm = np.random.RandomState(1).permutation(n)
    extra = {'lum': None, 'W': np.load(OUT / 'feats_W.npy'), 'Ghi': np.load(OUT / 'feats_Ghi.npy'), 'Glo': np.load(OUT / 'feats_Glo.npy')}
    extra['Wsh'] = extra['W'][perm]; extra['Gsh'] = extra['Ghi'][perm]; extra['WG'] = np.hstack([extra['W'], extra['Ghi']])
    E = extra[name]; Xf, Xr = (Lf, Lr) if E is None else (np.hstack([Lf, E]), np.hstack([Lr, E]))
    ll = np.full((n, 18), np.nan)
    for k in range(5):
        h = fold == k; ll[h] = p0a.vs.predict_pb115(Xf[~h], y[~h], Xr[h], 18); print(name, 'fold', k, flush=True)
    np.save(OUT / f'll_{name}.npy', ll)


def judge():
    tr, logA, y, fold = p0a.load_base(); n = len(y); grp = tr.prompt_id.values
    g = [p0a.LABELS.index('glm-5.3'), p0a.LABELS.index('glm-5.3-flash')]; order = np.argsort(-np.exp(logA)[:, g].sum(1), kind='stable')
    names = ('lum', 'W', 'Wsh', 'Ghi', 'Glo', 'Gsh', 'WG'); ll = {k: np.load(OUT / f'll_{k}.npy') for k in names}
    res = {}; rec = lambda q: [round(float((q[y == c] == c).mean()), 4) for c in g]
    for cov in (0.247, 0.40):
        m = int(round(cov * n)); p = {k: p0a.update(logA, ll[k], order[:m], n) for k in names}; rs = np.random.RandomState(0)
        r = dict(glm_recall={k: rec(v) for k, v in p.items()}, vs_base={k: p0a.paired(y, logA.argmax(1), v, grp, rs) for k, v in p.items()})
        for k in ('W', 'Wsh', 'Ghi', 'Glo', 'Gsh', 'WG'): r[f'{k}_vs_lum'] = p0a.paired(y, p['lum'], p[k], grp, rs)
        r['Ghi_vs_Glo'] = p0a.paired(y, p['Glo'], p['Ghi'], grp, rs)
        res[f'cover{cov}'] = r
    M = res['cover0.247']; W, G = M['W_vs_lum'], M['Ghi_vs_lum']
    passW = bool(W['delta'] >= W['two_sd'] and W['ci95'][0] > 0 and M['Wsh_vs_lum']['delta'] <= 0)
    passG = bool(G['delta'] >= G['two_sd'] and G['ci95'][0] > 0 and M['Gsh_vs_lum']['delta'] <= 0 and M['Ghi_vs_Glo']['delta'] > 0)

    def verdict(ok, d): return ('채택 후보' if d >= 0.007 else '묶음 후보(PASS)') if ok else ('묶음(FAIL, Δ>0)' if d > 0 else '기각')
    res['pass_W'], res['pass_G'] = passW, passG
    res['verdict_W'], res['verdict_G'] = verdict(passW, W['delta']), verdict(passG, G['delta'])
    json.dump(res, open(OUT / 'judge.json', 'w'), indent=1, ensure_ascii=False)
    fmt = lambda d: f"Δ {d['delta']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] 2SD {d['two_sd']:.4f} 고침 {d['fix']} / 망침 {d['brk']} f {d['f']:.4f}"
    line = (f"판정 입력(덮개 0.247): R2B-02 W {res['verdict_W']} — {fmt(W)}; 섞음 {M['Wsh_vs_lum']['delta']:+.4f} | "
            f"R2B-03 Ghi {res['verdict_G']} — {fmt(G)}; hi−lo {M['Ghi_vs_Glo']['delta']:+.4f}; 섞음 {M['Gsh_vs_lum']['delta']:+.4f} | "
            f"참고 WG {M['WG_vs_lum']['delta']:+.4f}, lum vs base {M['vs_base']['lum']['delta']:+.4f}")
    open(OUT / 'verdict_line.txt', 'w').write(line + '\n'); print(line)
    for cov in res:
        if cov.startswith('cover'): print(cov, {k: v['delta'] for k, v in res[cov].items() if k.endswith('_lum') or k == 'Ghi_vs_Glo'}, res[cov]['glm_recall'])


if __name__ == '__main__':
    with threadpool_limits(limits=1, user_api='blas'):
        {'feats': feats, 'arm': lambda: arm(sys.argv[2]), 'judge': judge}[sys.argv[1]]()
