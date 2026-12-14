"""v22-H4 sim (design 3bbef24): where does q38r go wrong in Av734q38b2? A-like S10 stand-in -> V1 stand-in on 2,699 honest
train OOF rows; q38r (public q38r4 OOF) at w 1.2 on the 25 % least-confident rows, before V1 (kernel order) vs after V1
(proxy order). V1 code (match_temperature, compute_hybrid_delta, ramp) copied from A's prefix_variant_stage.py.

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v22/H4_q38diag/sim_h4.py > analysis_v22/H4_q38diag/logs/sim_h4.log
"""
import json, runpy, io, contextlib, math
from pathlib import Path
import numpy as np
from scipy.special import log_softmax
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(ROOT / 'analysis_v21/H34_r3readers/measure_h34.py'))
B, M, J, y, G, fold, wba, spine, nq8, PBmt, LABELS = (ns[k] for k in ('B', 'M', 'J', 'y', 'G', 'fold', 'wba', 'spine', 'nq8', 'PBmt', 'LABELS'))
N = len(y); Q = M['q38r4_oof']; rs = lambda: np.random.RandomState(3)
assert abs(wba(y, B.argmax(1)) - 0.7109) <= 0.001

# ---- A's S10 stand-in (infer.py blend sk_div -> native share 0.40 -> decide_scores sinkhorn 0.30 / target mix 0.35) ----
def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
prior = np.bincount(y, minlength=18) + 1.0; prior /= prior.sum()
def decide_scores(P, sk=0.30, rho=0.35):
    Qm = P.copy(); marg = np.clip(P.mean(0), 1e-6, None); marg /= marg.sum()
    tgt = np.clip((1 - rho) * marg + rho * prior, 1e-6, None); tgt /= tgt.sum()
    for _ in range(100):
        Qm *= (len(Qm) * tgt[None, :]) / np.clip(Qm.sum(0, keepdims=True), 1e-12, None); Qm /= np.clip(Qm.sum(1, keepdims=True), 1e-12, None)
    return (1 - sk) * np.log(P + 1e-12) + sk * np.log(Qm + 1e-12)
logP = J.lsm(spine)
zA = np.log(np.maximum(softmax(decide_scores(softmax(0.6 * logP + 0.4 * nq8))), 1e-15))

# ---- V1 stand-in (A prefix_variant_stage.py) ----
H_REF, W_V1, ALPHA, MARG_W, MARG_HREF = 0.5692304418233374, 1.5, 0.50, 1.2, 0.90
def entropy(z): return float(-(np.exp(z) * z).sum(1).mean())
def match_temperature(z, h_ref):
    lo, hi = 1e-3, 1e3
    for _ in range(100):
        mid = math.sqrt(lo * hi)
        if entropy(log_softmax(z * mid, 1)) > h_ref: lo = mid
        else: hi = mid
    return math.sqrt(lo * hi)
g53, gf = LABELS.index('glm-5.3'), LABELS.index('glm-5.3-flash')
def marginal_logodds(ll):
    non = np.ones(18, bool); non[[g53, gf]] = False; p = np.clip(np.exp(ll), 1e-8, 1); po = np.clip(p[:, non].sum(1), 1e-8, 1)
    out = np.zeros_like(ll); npri = np.log(1 / non.sum())
    out[:, g53] = np.log(p[:, g53]) - (np.log(po) + npri); out[:, gf] = np.log(p[:, gf]) - (np.log(po) + npri); return out
def v1(z, cover):
    zl = log_softmax(z, 1); mass = np.exp(zl[:, [g53, gf]]).sum(1); order = np.argsort(-mass, kind='stable')
    n = int(cover * N); sel = order[:n]; ll = PBmt[sel]; m3 = marginal_logodds(ll)
    tp18 = match_temperature(zl, H_REF); w18 = W_V1 / tp18; tp3 = match_temperature(zl, MARG_HREF); w3 = MARG_W / tp3
    delta = (1 - ALPHA) * w18 * ll + ALPHA * w3 * m3
    pos = np.empty(N, int); pos[order] = np.arange(N); ramp = np.clip((pos[sel] / N - .30) / .10, 0, 1)
    delta = delta + .10 * ramp[:, None] * (w3 * m3 - w18 * ll)
    post = zl.copy(); post[sel] += delta
    return post, dict(tp18=round(tp18, 4), w18=round(w18, 4), tp3=round(tp3, 4), entropy=round(entropy(zl), 4)), set(sel.tolist())
def low25(z):
    s = np.sort(z, 1); return np.argsort(s[:, -1] - s[:, -2], kind='stable')[:int(math.ceil(0.25 * N))]
def add_q(z, w, rows=None):
    z = log_softmax(z, 1).copy() if rows is not None else z.copy()
    rows = low25(z) if rows is None else rows; z[rows] += w * Q[rows]; return z, rows

res = dict(standalone=dict(spine=round(wba(y, spine.argmax(1)), 4), zA=round(wba(y, zA.argmax(1)), 4), B=round(wba(y, B.argmax(1)), 4),
                           q38r4=round(wba(y, Q.argmax(1)), 4), PBmt=round(wba(y, PBmt.argmax(1)), 4)))
sel_zA = low25(zA)
res['zA_low25'] = dict(acc_zA=round(float((zA[sel_zA].argmax(1) == y[sel_zA]).mean()), 4), acc_q38r=round(float((Q[sel_zA].argmax(1) == y[sel_zA]).mean()), 4),
                       agree=round(float((Q[sel_zA].argmax(1) == zA[sel_zA].argmax(1)).mean()), 4),
                       zA_margin_med=round(float(np.median(np.diff(np.sort(zA[sel_zA], 1)[:, -2:], 1))), 3),
                       q38r_margin_med=round(float(np.median(np.diff(np.sort(Q[sel_zA], 1)[:, -2:], 1))), 3),
                       q38r_top_med=round(float(np.median(np.exp(Q[sel_zA]).max(1))), 3))
Bn = J.lsm(B / 3.0); selB = low25(Bn)
res['proxy_Bn_low25'] = dict(acc_Bn=round(float((Bn[selB].argmax(1) == y[selB]).mean()), 4), acc_q38r=round(float((Q[selB].argmax(1) == y[selB]).mean()), 4),
                             Bn_margin_med=round(float(np.median(np.diff(np.sort(Bn[selB], 1)[:, -2:], 1))), 3), overlap_with_zA_low25=round(len(set(selB) & set(sel_zA)) / len(selB), 3))
for cover in (0.40, 0.25):
    A0, iA0, sA0 = v1(zA, cover)
    r = dict(A0_ba=round(wba(y, A0.argmax(1)), 4), V1_on_zA=J.paired(y, zA.argmax(1), A0.argmax(1), G, rs()), A0_info=iA0)
    for w in (0.2, 0.4, 0.6, 0.8, 1.2):
        zk, rk = add_q(zA, w); K, iK, sK = v1(zk, cover)
        Pp, rp = add_q(A0, w)
        r[f'w{w}'] = dict(K_vs_A0=J.paired(y, A0.argmax(1), K.argmax(1), G, rs()), P_vs_A0=J.paired(y, A0.argmax(1), Pp.argmax(1), G, rs()),
                          K_vs_P=J.paired(y, Pp.argmax(1), K.argmax(1), G, rs()), K_info=iK, v1_sel_overlap=round(len(sA0 & sK) / max(1, len(sA0)), 3),
                          q_rows_in_v1=round(len(set(rk.tolist()) & sK) / len(rk), 3),
                          changed_K=int((K.argmax(1) != A0.argmax(1)).sum()), changed_P=int((Pp.argmax(1) != A0.argmax(1)).sum()))
        if w == 1.2:   # split the kernel effect: temperature only (q38r added but V1's T' / order taken from zA) vs everything
            zl = log_softmax(zk, 1); post = zl.copy(); A0l = log_softmax(zA, 1); post[:] = zl + (A0 - A0l)   # V1's delta exactly as on zA
            r['w1.2']['K_fixedV1_vs_A0'] = J.paired(y, A0.argmax(1), post.argmax(1), G, rs())
            r['w1.2']['K_vs_K_fixedV1'] = J.paired(y, post.argmax(1), K.argmax(1), G, rs())
    Pa = A0 + 0.2 * Q; r['author_all_rows_w0.2_after_V1'] = J.paired(y, A0.argmax(1), Pa.argmax(1), G, rs())
    # nested w (proxy rule, grid 0..1.5 step 0.05) on this A-like base, both orders
    grid = np.round(np.arange(0, 1.501, 0.05), 2)
    for tag in ('K', 'P'):
        ws = []; out = A0.argmax(1).copy(); cache = {}
        def pred(w):
            if w not in cache:
                cache[w] = (v1(add_q(zA, w)[0], cover)[0] if tag == 'K' else add_q(A0, w)[0]).argmax(1)
            return cache[w]
        for k in range(5):
            a = fold != k; b = fold == k
            w = max(grid, key=lambda w: (wba(y[a], pred(w)[a]), -w)); ws.append(float(w)); out[b] = pred(w)[b]
        r[f'nested_{tag}'] = dict(fold_w=ws, w_med=float(np.median(ws)), vs_A0=J.paired(y, A0.argmax(1), out, G, rs()))
    res[f'cover{cover}'] = r
# C6: true-prompt-group structure (18 rows per prompt, one per label): distinct argmax labels per group
def distinct(L): return round(float(np.mean([len(set(L[G == g].argmax(1).tolist())) for g in np.unique(G)])), 3)
res['C6_distinct_per_group'] = {k: distinct(v) for k, v in dict(q38r4_oof=Q, q38r4_s1=M['q38r4_s1'], q14_seth=M['q14_seth'], q38_mix=M['q38_mix'], spine=spine, B=B, truth=np.eye(18)[y]).items()}
res['group_size'] = int(np.bincount(np.unique(G, return_inverse=True)[1]).mean())
print(json.dumps(res, indent=1)); json.dump(res, open(HERE / 'sim_h4.json', 'w'), indent=1)
