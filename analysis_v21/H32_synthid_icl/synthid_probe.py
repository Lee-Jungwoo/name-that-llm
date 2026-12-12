"""v21-H32 K5: Gemini SynthID-Text 흔적 키 없는 CPU 검사 (design.md K5, 결과 전 커밋 56e3faa).

    out/venv_torch/venv/bin/python analysis_v21/H32_synthid_icl/synthid_probe.py --selftest
    out/venv_torch/venv/bin/python analysis_v21/H32_synthid_icl/synthid_probe.py [--n 4500] [--jk 20] [--out out/v21/H32/k5]

통계(h토큰 문맥 k, 다음 토큰 j, 같은 글 안 같은 문맥은 첫 번만):
  Cw(k) = Σ n_kj(n_kj−1) / (n_k(n_k−1))         (n_k ≥ NMIN = 2, 덧붙임 K5-6)
  Cx(k1,k2) = Σ p_k1j p_k2j  (뒤 h−1토큰이 같고 맨 앞 토큰만 다른 문맥 쌍)
  R = Σ_s X_s / Σ_s W_s  — 열쇠가 h토큰 문맥 전체에 걸리면 R이 낮아짐.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TOK = ROOT / 'out/v12/H10/tokenizers/gemma/tokenizer.json'
POOL = ROOT / 'out/v20/T/pool20/ntl_open_pool.parquet'
MAXTOK, NMIN, NTOP = 256, 2, 9   # NMIN 5 → 2: 덧붙임 K5-6(결과 전)
HS = (3, 4, 5)
M64 = np.uint64(0x100000001B3)
GEM = ['gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash']


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def mix(*cols):
    h = np.full(len(cols[0]), 0xCBF29CE484222325, np.uint64)
    with np.errstate(over='ignore'):
        for c in cols:
            h = (h ^ c.astype(np.uint64)) * M64
            h ^= h >> np.uint64(29)
    return h


def events(seqs, h):
    """seqs: list of int arrays. → dict(row, ctx, suf, nxt), 같은 글 안 같은 ctx는 첫 번만."""
    R, C, S, N = [], [], [], []
    for r, s in enumerate(seqs):
        L = len(s)
        if L <= h: continue
        w = np.lib.stride_tricks.sliding_window_view(s, h + 1)
        ctx = mix(*[w[:, i] for i in range(h)]); suf = mix(*[w[:, i] for i in range(1, h)])
        _, first = np.unique(ctx, return_index=True); first.sort()
        R.append(np.full(len(first), r, np.int32)); C.append(ctx[first]); S.append(suf[first]); N.append(w[first, h].astype(np.int64))
    return dict(row=np.concatenate(R), ctx=np.concatenate(C), suf=np.concatenate(S), nxt=np.concatenate(N))


def ctx_table(ev, mask=None):
    """→ DataFrame (ctx, suf, nxt, n, nk) for contexts with nk ≥ NMIN."""
    d = pd.DataFrame({k: (v if mask is None else v[mask]) for k, v in ev.items() if k != 'row'})
    g = d.groupby(['ctx', 'nxt'], sort=False).agg(n=('suf', 'size'), suf=('suf', 'first')).reset_index()
    g['nk'] = g.groupby('ctx').n.transform('sum')
    return g[g.nk >= NMIN].reset_index(drop=True)


def stat_R(g, want_top=False):
    g = g.copy(); g['p'] = g.n / g.nk; g['cw'] = g.n * (g.n - 1) / (g.nk * (g.nk - 1))
    cw = g.groupby('ctx').agg(cw=('cw', 'sum'), suf=('suf', 'first'), nk=('nk', 'first'))
    m = cw.groupby('suf').size(); good = m[m >= 2].index
    cw2 = cw[cw.suf.isin(good)]
    W = cw2.groupby('suf').cw.mean()
    gs = g[g.suf.isin(good)]
    ab = gs.assign(p2=gs.p * gs.p).groupby(['suf', 'nxt']).agg(A=('p', 'sum'), B=('p2', 'sum'))
    ps = ((ab.A ** 2 - ab.B) / 2).groupby(level=0).sum()
    mm = m.loc[good]; X = ps.reindex(good).fillna(0) / (mm * (mm - 1) / 2)
    out = dict(R=float(X.sum() / W.sum()), n_suf=int(len(good)), n_ctx=int(len(cw2)), W=float(W.mean()), X=float(X.mean()))
    if want_top:
        t = g[g.nk >= NTOP].groupby('ctx').agg(mx=('n', 'max'), nk=('nk', 'first'))
        out['T'] = float((t.mx / t.nk).mean()); out['n_ctx_T'] = int(len(t))
    return out


def jackknife(ev, nrows, G, h, seed=0):
    full = stat_R(ctx_table(ev), want_top=(h == 4))
    grp = np.random.RandomState(seed).randint(0, G, nrows)[ev['row']]
    loo = np.array([stat_R(ctx_table(ev, grp != k))['R'] for k in range(G)])
    full['jk_sd'] = float(np.sqrt((G - 1) / G * ((loo - loo.mean()) ** 2).sum()))
    return full


def dists(g):
    """ctx → (nxt → p), Cw per ctx — Q 계산용."""
    g = g.copy(); g['p'] = g.n / g.nk; g['cw'] = g.n * (g.n - 1) / (g.nk * (g.nk - 1))
    return g[['ctx', 'nxt', 'p']], g.groupby('ctx').cw.sum()


def stat_Q(da, db):
    (pa, cwa), (pb, cwb) = da, db
    common = cwa.index.intersection(cwb.index)
    if len(common) < 20: return dict(Q=float('nan'), n=int(len(common)))
    m = pa[pa.ctx.isin(common)].merge(pb[pb.ctx.isin(common)], on=['ctx', 'nxt'], how='inner')
    cross = (m.p_x * m.p_y).groupby(m.ctx).sum().reindex(common).fillna(0)
    return dict(Q=float(cross.mean() / np.sqrt(cwa.loc[common].mean() * cwb.loc[common].mean())), n=int(len(common)))


# ---------------- selftest ----------------
def synth(nseq, L, V, key=None, delta=1.5, seed=0):
    rs = np.random.RandomState(seed); T = np.random.RandomState(123).dirichlet(np.full(V, 0.3), size=(V, V))
    X = np.zeros((nseq, L), np.int64); X[:, :4] = rs.randint(0, V, (nseq, 4))
    toks = np.arange(V, dtype=np.uint64)
    for t in range(4, L):
        P = T[X[:, t - 2], X[:, t - 1]].copy()
        if key is not None:
            c = mix(X[:, t - 4], X[:, t - 3], X[:, t - 2], X[:, t - 1], np.full(nseq, key))
            green = ((mix(np.repeat(c, V), np.tile(toks, nseq)) >> np.uint64(7)) & np.uint64(1)).reshape(nseq, V).astype(float)
            P = P * np.exp(delta * green); P /= P.sum(1, keepdims=True)
        u = rs.rand(nseq, 1); X[:, t] = np.minimum((P.cumsum(1) < u).sum(1), V - 1)
    return [x for x in X]


def selftest():
    res = {}
    for nm, key, seed in [('nowm0', None, 0), ('nowm1', None, 1), ('wm', 777, 2)]:
        seqs = synth(4000, 120, 30, key=key, seed=seed); res[nm] = jackknife(events(seqs, 4), len(seqs), 20, 4)
        log('selftest', nm, res[nm])
    z_wm = (res['nowm0']['R'] - res['wm']['R']) / np.hypot(res['nowm0']['jk_sd'], res['wm']['jk_sd'])
    z_nk = (res['nowm0']['R'] - res['nowm1']['R']) / np.hypot(res['nowm0']['jk_sd'], res['nowm1']['jk_sd'])
    ok = bool(z_wm >= 4 and abs(z_nk) < 3)
    log(f'SELFTEST {"PASS" if ok else "FAIL"}: z(wm) {z_wm:.2f} (≥4), z(no-key seeds) {z_nk:.2f} (|z|<3)')
    return ok, dict(z_wm=float(z_wm), z_nokey=float(z_nk), **{k: v for k, v in res.items()})


# ---------------- main ----------------
def route_cat(r):
    r = (r or '').strip().lower()
    if r == '': return 'blank'
    if 'vertex' in r: return 'vertex'
    if 'studio' in r or r == 'google': return 'aistudio'
    if 'proxy' in r or 'kaggle' in r or 'benchmark' in r: return 'proxy'
    return 'other'


def main(a):
    from tokenizers import Tokenizer
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ok, st = selftest()
    (out / 'selftest.json').write_text(json.dumps(st, indent=1))
    if not ok:
        print('== H32 K5 FAIL selftest'); sys.exit(1)
    tok = Tokenizer.from_file(str(TOK))
    P = pd.read_parquet(POOL, columns=['text', 'model', 'gen_route'])
    assert len(P) == 245586, len(P)
    tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv')
    trset = set(tr.text)
    P = P[~P.text.isin(trset)].drop_duplicates('text')
    labels = sorted(P.model.unique()); assert len(labels) == 18
    small = [l for l in labels if (P.model == l).sum() < a.n]; labels = [l for l in labels if l not in small]
    log('excluded (pool rows < n)', small)
    corp, routes = {}, {}
    for lab in labels:
        q = P[P.model == lab]; q = q.sample(n=min(a.n, len(q)), random_state=0)
        corp[lab] = list(q.text) + list(tr.text[tr.model == lab]); routes[lab] = q
    log('corpora', {k: len(v) for k, v in corp.items()})

    def enc(texts):
        return [np.array(e.ids[:MAXTOK], np.int64) for e in tok.encode_batch(list(texts), add_special_tokens=False)]

    seqs = {lab: enc(t) for lab, t in corp.items()}
    log('tokenized; mean tok', {k: round(float(np.mean([len(s) for s in v])), 1) for k, v in seqs.items()})
    res = {h: {} for h in HS}; Dq = {}
    for h in HS:
        for lab in labels:
            ev = events(seqs[lab], h)
            res[h][lab] = jackknife(ev, len(seqs[lab]), a.jk, h) if h == 4 else dict(stat_R(ctx_table(ev)), jk_sd=0.0)
            if h == 4: Dq[lab] = dists(ctx_table(ev))
            log(f'h{h}', lab, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in res[h][lab].items()})
    summ = {}
    for h in HS:
        ng = [l for l in labels if l not in GEM]; Rn = np.array([res[h][l]['R'] for l in ng])
        mu, sdb = float(Rn.mean()), float(Rn.std(ddof=1))
        zz = {g: float((mu - res[h][g]['R']) / np.hypot(sdb, res[h][g]['jk_sd'])) for g in GEM}
        summ[h] = dict(nongem_mean=mu, nongem_sd=sdb, nongem_min=float(Rn.min()), z=zz,
                       below_min={g: bool(res[h][g]['R'] < Rn.min()) for g in GEM}, excluded=small)
        log(f'h{h} summary', summ[h])
    # Q (h = 4)
    def pairs(ls): return [(ls[i], ls[j]) for i in range(len(ls)) for j in range(i + 1, len(ls))]
    gpt = [l for l in labels if l.startswith('gpt')]; cla = [l for l in labels if l.startswith('claude')]
    Q = {f'{x}|{y}': stat_Q(Dq[x], Dq[y]) for x, y in pairs(GEM) + pairs(gpt) + pairs(cla)}
    qg = np.array([Q[f'{x}|{y}']['Q'] for x, y in pairs(GEM)]); qc = np.array([Q[f'{x}|{y}']['Q'] for x, y in pairs(gpt) + pairs(cla)])
    qsum = dict(gem_mean=float(np.nanmean(qg)), ctrl_mean=float(np.nanmean(qc)), ctrl_sd=float(np.nanstd(qc, ddof=1)))
    qsum['z_gem_lower'] = float((qsum['ctrl_mean'] - qsum['gem_mean']) / qsum['ctrl_sd'])
    log('Q', qsum)
    # 판정 (design K5-4)
    s4 = summ[4]
    c1_lab = [g for g in GEM if s4['z'][g] >= 4 and s4['below_min'][g]]
    c1 = len(c1_lab) > 0
    c2a = c1 and any(s4['z'][g] < 2 for g in GEM)
    c2b = c1 and len(c1_lab) == 4 and qsum['z_gem_lower'] > 2
    verdict = 'PASS' if (c1 and (c2a or c2b)) else ('FAIL(조건 1만: 흔적 있으나 판 못 가름)' if c1 else 'FAIL(조건 1 거짓: 흔적 없음)')
    # 참고: Gemini 경로 갈래
    rt = {}
    for g in GEM:
        q = P[P.model == g].copy(); q['rc'] = q.gen_route.map(route_cat)
        for rc, qq in q.groupby('rc'):
            if len(qq) < 1500: continue
            qq = qq.sample(n=min(a.n, len(qq)), random_state=0); sq = enc(qq.text)
            r4 = jackknife(events(sq, 4), len(sq), 10, 4)
            ref = []
            for l in [l for l in labels if l not in GEM]:
                ss = seqs[l][:len(sq)]; ref.append(stat_R(ctx_table(events(ss, 4)))['R'])
            rt[f'{g}|{rc}'] = dict(rows=len(qq), R=r4['R'], jk_sd=r4['jk_sd'], ref_mean=float(np.mean(ref)), ref_sd=float(np.std(ref, ddof=1)),
                                   z=float((np.mean(ref) - r4['R']) / np.hypot(np.std(ref, ddof=1), r4['jk_sd'])))
            log('route', g, rc, rt[f'{g}|{rc}'])
    full = dict(res={str(h): v for h, v in res.items()}, summary={str(h): v for h, v in summ.items()}, Q=Q, Q_summary=qsum, routes=rt,
                c1=c1, c1_labels=c1_lab, c2a=c2a, c2b=c2b, verdict=verdict, n=a.n, jk=a.jk, tokenizer_sha='7b512484de7440c449024ae8686cb8dbab12f2cf59bb53aaa89760cd6d86320a')
    (out / 'k5_result.json').write_text(json.dumps(full, indent=1, ensure_ascii=False))
    z4 = ', '.join(f"{g.replace('gemini-', '')} R {res[4][g]['R']:.4f} z {s4['z'][g]:+.2f}" for g in GEM)
    line = (f"판정 입력: K5 {verdict} — h4 비 Gemini R {s4['nongem_mean']:.4f} ± {s4['nongem_sd']:.4f} (min {s4['nongem_min']:.4f}); {z4}; "
            f"조건 1 {c1} {c1_lab}, 2a {c2a}, 2b {c2b}; Q Gemini {qsum['gem_mean']:.4f} vs 형제 {qsum['ctrl_mean']:.4f} ± {qsum['ctrl_sd']:.4f}; "
            f"selftest z(wm) {st['z_wm']:.1f}")
    (out / 'verdict_line.txt').write_text(line + '\n'); print(line)
    print('== H32 K5 DONE')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--selftest', action='store_true'); p.add_argument('--n', type=int, default=6900)
    p.add_argument('--jk', type=int, default=20); p.add_argument('--out', default=str(ROOT / 'out/v21/H32/k5'))
    a = p.parse_args()
    if a.selftest:
        ok, _ = selftest(); sys.exit(0 if ok else 1)
    main(a)
