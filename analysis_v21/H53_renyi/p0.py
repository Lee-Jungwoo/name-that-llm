"""v21-H53 P0 (design.md, 결과 전 고정). R2C-04 다중척도 Rényi + 저확률 · 예측 가능 문맥 토큰 → A 115열 머리 대리(H40 틀).
  python p0.py feats              # logs/feats_R.npy (22열, V1 teddy 160캡 흔적) · H40 feats(Glo 30열, H40 p0.feats 그대로)
  python p0.py qfeats NPZ         # PC Qwen3-8B 토큰 흔적(pc/lik_renyi.py) → logs/feats_Q.npy (14열) · logs/approx_check.json
  python p0.py arm <name> [seed]  # logs/ll_<name>[_s<seed>].npy   name: lum R Rsh Glo Glosh RG Q Qsh
  python p0.py judge              # logs/judge.json · logs/verdict_line.txt
H40 p0.py(fe483fb) · H38 p0a.py(244e218)의 대리 틀을 그대로 씀: A 근사 OOF mean3 · B0 5 fold · A predict_pb115 머리 · compute_hybrid_delta.
seed 2 = predict_pb115의 LGBM random_state (42, 1042, 2042) → (7, 1007, 2007) (머리 값만 바꿈, 나머지 같음).
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H38_v1cap')); sys.path.insert(0, str(ROOT / 'analysis_v21/H40_tokentrace'))
import p0a  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402
OUT = ROOT / 'analysis_v21/H53_renyi/logs'
CAP = 160  # A 셀 30 · 31 --max-text-tokens
QP, QL = 0.3, 0.2  # 예측 가능 문맥 = 글 안 엔트로피 하위 30 %, 그 안 저확률 = lp 하위 20 % (카드 수식 Q_0.3, 결과 전 고정)


def tok(s):
    lp, h, m2, rk = (s[:, i].astype(np.float64) for i in range(4))
    var = np.maximum(m2 - h * h, 1e-9); return lp, h, var, rk


def lowprob_pred(lp, h, z, rk):
    """예측 가능 문맥(h ≤ Q0.3) 안 저확률(lp ≤ 그 안 Q0.2) 토큰 요약 4열."""
    P = h <= np.quantile(h, QP); lpP = lp[P]; L = P.copy(); L[P] = lpP <= np.quantile(lpP, QL)
    N = ~P; LN = N.copy()
    if N.any(): LN[N] = lp[N] <= np.quantile(lp[N], QL)
    sal = lp[L].mean() - (lp[LN].mean() if LN.any() else lp[L].mean())
    return [lp[L].mean(), z[L].mean(), (rk[P] > 0).mean(), sal]


def rfeats_one(s):
    """한 모델 9열: 누적 2차 근사 Rényi Ĥ_α = H − (α−1)/2 · Var (α 0.5 · 2 · 5), top-1 토큰의 정확한 H_∞ = −lp, 스펙트럼 기울기, 저확률 · 예측 가능 4열."""
    lp, h, var, rk = tok(s); z = (lp + h) / np.sqrt(var); t1 = rk == 0
    h05, h2, h5 = h + var / 4, np.maximum(h - var / 2, 0), np.maximum(h - 2 * var, 0)
    hinf = (-lp[t1]).mean() if t1.any() else 0.0; slope = (h05 + lp)[t1].mean() if t1.any() else 0.0
    return [h05.mean(), h2.mean(), h5.mean(), hinf, slope] + lowprob_pred(lp, h, z, rk)


def rfeats_pair(sf, sg):
    """GLM − Flash 4열: 함께 예측 가능(평균 h ≤ Q0.3) · 저확률(평균 lp ≤ 그 안 Q0.2) 토큰의 dlp · dz, top-1 불일치율, P 안 dlp."""
    n = min(len(sf), len(sg)); lpf, hf, vf, rkf = tok(sf[:n]); lpg, hg, vg, rkg = tok(sg[:n])
    zf, zg = (lpf + hf) / np.sqrt(vf), (lpg + hg) / np.sqrt(vg); hm, lm = 0.5 * (hf + hg), 0.5 * (lpf + lpg)
    P = hm <= np.quantile(hm, QP); L = P.copy(); L[P] = lm[P] <= np.quantile(lm[P], QL)
    return [(lpg - lpf)[L].mean(), (zg - zf)[L].mean(), ((rkf == 0) ^ (rkg == 0))[P].mean(), (lpg - lpf)[P].mean()]


def feats():
    import p0 as h40  # H40 p0.feats(fe483fb)를 고치지 않고 OUT만 이 폴더로 돌림 → feats_Glo.npy 같은 정의
    h40.OUT = OUT; h40.feats()
    tr, *_ = p0a.load_base(); fl, gl = p0a.traces(CAP, tr.id.astype(str).values)
    R = np.array([rfeats_one(a) + rfeats_one(b) + rfeats_pair(a, b) for a, b in zip(fl, gl)], float)
    assert R.shape[1] == 22 and np.isfinite(R).all(), R.shape
    np.save(OUT / 'feats_R.npy', R); print('R', R.shape)


def qfeats(npz):
    """PC Qwen3-8B-Base 토큰 흔적 → 정확한 Rényi 14열 + 근사 점검(판정 밖)."""
    tr, *_ = p0a.load_base(); z = np.load(npz, allow_pickle=True); ids = z['ids'].astype(str)
    assert np.array_equal(ids, tr.id.astype(str).values), 'Qwen 흔적 행 순서가 train.csv와 다름'
    T, off = z['tok'].astype(np.float64), z['offsets']  # 열: lp h m2 rank H0.5 H2 H5 Hinf
    Q, cors = [], {a: [] for a in ('h05', 'h2', 'h5')}
    for i in range(len(ids)):
        s = T[off[i]:off[i + 1]]; lp, h, m2, rk, H05, H2, H5, Hi = s.T; var = np.maximum(m2 - h * h, 1e-9); zz = (lp + h) / np.sqrt(var)
        Q.append([H05.mean(), H2.mean(), H5.mean(), Hi.mean(), (Hi - H05).mean(), (H2 - Hi).std(), H2.std()]
                 + lowprob_pred(lp, H2, zz, rk)  # 예측 가능 = 정확한 H_2 하위 30 %
                 + [(Hi - H05)[H2 <= np.quantile(H2, QP)].mean(), (lp + Hi).mean(), (lp + Hi)[rk > 0].mean() if (rk > 0).any() else 0.0])
        for a, ex, ap in (('h05', H05, h + var / 4), ('h2', H2, np.maximum(h - var / 2, 0)), ('h5', H5, np.maximum(h - 2 * var, 0))):
            cors[a].append((ex, ap))
    Q = np.array(Q, float); assert Q.shape[1] == 14 and np.isfinite(Q).all(), Q.shape
    np.save(OUT / 'feats_Q.npy', Q)
    chk = {a: round(float(np.corrcoef(np.concatenate([e for e, _ in v]), np.concatenate([p for _, p in v]))[0, 1]), 4) for a, v in cors.items()}
    json.dump(dict(token_corr_exact_vs_cumulant=chk, n_tok=int(off[-1])), open(OUT / 'approx_check.json', 'w'), indent=1); print('Q', Q.shape, chk)


def arm(name, seed=1):
    tr, logA, y, fold = p0a.load_base(); n = len(y)
    Lf, Lr = p0a.X_lumibee(tr), p0a.X_teddy(CAP, tr)  # 맞춤 = A 꼴(lumibee), 읽기 = test 꼴(160캡)
    perm = np.random.RandomState(1).permutation(n); L = lambda k: np.load(OUT / f'feats_{k}.npy')
    mk = {'lum': lambda: None, 'R': lambda: L('R'), 'Rsh': lambda: L('R')[perm], 'Glo': lambda: L('Glo'), 'Glosh': lambda: L('Glo')[perm],
          'RG': lambda: np.hstack([L('R'), L('Glo')]), 'Q': lambda: L('Q'), 'Qsh': lambda: L('Q')[perm]}
    E = mk[name](); Xf, Xr = (Lf, Lr) if E is None else (np.hstack([Lf, E]), np.hstack([Lr, E]))
    if seed == 2:  # LGBM 씨앗만 바꿈 (값 고정은 결과 전)
        import lightgbm as lgb
        Orig = lgb.LGBMClassifier
        def factory(**k):  # v1_stage가 함수 안에서 lgb.LGBMClassifier(...)를 부르므로 모듈 속성만 바꿈(클래스 그대로)
            k['random_state'] = {42: 7, 1042: 1007, 2042: 2007}[k['random_state']]; return Orig(**k)
        lgb.LGBMClassifier = factory
    ll = np.full((n, 18), np.nan)
    for k in range(5):
        h = fold == k; ll[h] = p0a.vs.predict_pb115(Xf[~h], y[~h], Xr[h], 18); print(name, seed, 'fold', k, flush=True)
    np.save(OUT / f"ll_{name}{'' if seed == 1 else '_s2'}.npy", ll)


def judge():
    tr, logA, y, fold = p0a.load_base(); n = len(y); grp = tr.prompt_id.values
    g = [p0a.LABELS.index('glm-5.3'), p0a.LABELS.index('glm-5.3-flash')]; order = np.argsort(-np.exp(logA)[:, g].sum(1), kind='stable')
    have = [k for k in ('lum', 'R', 'Rsh', 'Glo', 'Glosh', 'RG', 'Q', 'Qsh', 'lum_s2', 'R_s2', 'Glo_s2', 'Q_s2') if (OUT / f'll_{k}.npy').exists()]
    ll = {k: np.load(OUT / f'll_{k}.npy') for k in have}; res = {}
    for cov in (0.247, 0.40):
        m = int(round(cov * n)); p = {k: p0a.update(logA, ll[k], order[:m], n) for k in have}; rs = np.random.RandomState(0)
        r = dict(vs_base={k: p0a.paired(y, logA.argmax(1), v, grp, rs) for k, v in p.items()})
        for k in have:
            if k == 'lum' or k == 'lum_s2': continue
            r[f'{k}_vs_lum'] = p0a.paired(y, p['lum_s2' if k.endswith('_s2') else 'lum'], p[k], grp, rs)
        res[f'cover{cov}'] = r
    A, B = res['cover0.247'], res['cover0.4']  # R55 코드 일치: f'{0.40}' = '0.4'

    def gate(k, sh):
        if f'{k}_vs_lum' not in A: return None
        d = A[f'{k}_vs_lum']; s2 = A.get(f'{k}_s2_vs_lum', {}).get('delta')
        c = dict(ge_2sd=d['delta'] >= d['two_sd'], lo_gt0=d['ci95'][0] > 0, gt_shuffle=d['delta'] > A[f'{sh}_vs_lum']['delta'],
                 seed2_gt0=(s2 is not None and s2 > 0), cover040_gt0=B[f'{k}_vs_lum']['delta'] > 0)
        ok = bool(all(c.values())); v = ('채택 후보' if d['delta'] >= 0.007 else '묶음 후보(PASS)') if ok else ('묶음(FAIL, Δ>0)' if d['delta'] > 0 else '기각')
        return dict(conds={a: bool(b) for a, b in c.items()}, pass_=ok, verdict=v)
    res['gate'] = {k: gate(k, sh) for k, sh in (('R', 'Rsh'), ('Glo', 'Glosh'), ('Q', 'Qsh'))}
    json.dump(res, open(OUT / 'judge.json', 'w'), indent=1, ensure_ascii=False)
    fmt = lambda d: f"Δ {d['delta']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] 2SD {d['two_sd']:.4f} 고침 {d['fix']} / 망침 {d['brk']} f {d['f']:.4f}"
    parts = []
    for k, sh in (('R', 'Rsh'), ('Glo', 'Glosh'), ('Q', 'Qsh')):
        gk = res['gate'][k]
        if gk is None: continue
        parts.append(f"{k} {gk['verdict']} — {fmt(A[f'{k}_vs_lum'])}; 섞음 {A[f'{sh}_vs_lum']['delta']:+.4f}; seed2 {A.get(f'{k}_s2_vs_lum', {}).get('delta')}; "
                     f"덮개0.40 {B[f'{k}_vs_lum']['delta']:+.4f}")
    if 'RG_vs_lum' in A: parts.append(f"참고 RG {A['RG_vs_lum']['delta']:+.4f}")
    line = '판정 입력(덮개 0.247): ' + ' | '.join(parts) + f" | lum vs base {A['vs_base']['lum']['delta']:+.4f}"
    open(OUT / 'verdict_line.txt', 'w').write(line + '\n'); print(line)


if __name__ == '__main__':
    with threadpool_limits(limits=1, user_api='blas'):
        c = sys.argv[1]
        if c == 'feats': feats()
        elif c == 'qfeats': qfeats(sys.argv[2])
        elif c == 'arm': arm(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1)
        elif c == 'judge': judge()
