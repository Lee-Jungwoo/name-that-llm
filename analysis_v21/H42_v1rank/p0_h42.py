"""v21-H42 P0 (design 3172fb3, 결과 전).
R2b-01: INT4 PB-115 표의 순위 유래 열을 lumibee(IQ3) 값으로 채우면 H36 PASS 조건이 서는가.
R2b-03: V1이 읽을 행을 GLM 질량 순 대신 3-way 엔트로피 순으로.
H36 p0_int4.py의 함수를 import해 그대로 씀(읽기만).
    PYTHONPATH=<lightgbm> nice -n 10 .venv/bin/python analysis_v21/H42_v1rank/p0_h42.py [--selftest]
"""
import json, sys, time, argparse
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H36_glmint4'))
import p0_int4 as H  # noqa: E402  (sys.path · A 모듈 · judge_h20을 같이 올림)
from judge_h20 import load_base, paired, LABELS  # noqa: E402
from ntl_eval import wba  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

OUT = ROOT / 'out/v21/H42'; LOGD = ROOT / 'analysis_v21/H42_v1rank/logs'
CONST4 = ['glm53:top5', 'glm53:top20', 'glm53:rank_ge100', 'p:excl_t5_f']
TWIST8 = ['glm53:logrank_mean', 'glm53:logrk_hi_ent', 'd:logrank_mean', 'p:dlrk_mean', 'p:dlrk_std', 'p:dlrk_tstat', 'p:excl_t5_g', 'p:excl_t5_diff']
C_INT4, COVER_A = 0.3272, H.COVER_A
G53, GF = LABELS.index('glm-5.3'), LABELS.index('glm-5.3-flash')


def pr(*a):
    print(*a, flush=True)


def load_all():
    tr, logA, y, fold = load_base(); ids = tr.id.astype(str).values; n = len(y)
    spec = json.loads((H.PB / 'spec.json').read_text()); cols = spec['features_54'] + spec['features_61']
    frames = {t: pd.read_csv(H.PB / f'{t}_features.csv', dtype={'id': str}).set_index('id') for t in ('flash', 'glm53')}
    X_lumi = np.column_stack((H.A.build_54_matrix(frames, ids, spec['features_54'], spec['diff_features']),
                              pd.read_parquet(H.PB / 'paired_token_features.parquet').loc[ids, spec['features_61']].to_numpy(float)))
    from paired_reader import paired_matrix
    X_160 = paired_matrix(H.read_traces('glm53flash', ids), H.read_traces('glm53', ids), tr.text.values, spec)
    fr = pd.read_parquet(H.SID / 'pb_train_int4_d9.parquet'); fr.index = fr['id'].astype(str)
    X_int4 = fr.loc[ids, cols].to_numpy(float); ntok = fr.loc[ids, 'glm53:n_tok'].to_numpy(int)
    assert X_lumi.shape == X_160.shape == X_int4.shape == (n, 115)
    return tr, logA, y, fold, ids, cols, X_lumi, X_160, X_int4, ntok


def glm_bin_ba(z, y):
    fam = (y == G53) | (y == GF); pred = np.where(z[fam, G53] >= z[fam, GF], G53, GF); t = y[fam]
    return float(0.5 * ((pred[t == G53] == G53).mean() + (pred[t == GF] == GF).mean()))


def arm_stats(z, y, base, sel=None):
    p = z.argmax(1)
    d = dict(ba=round(wba(y, p), 4), changed_vs_base=int((p != base).sum()), glm_recall=[round(float((p[y == c] == c).mean()), 4) for c in (G53, GF)],
             glm_bin_ba_post=round(glm_bin_ba(z, y), 4))
    return p, d


def r2b01(res, tr, logA, y, fold, cols, X_lumi, X_160, X_int4, LL36, selftest):
    ci = {c: cols.index(c) for c in cols}; i4 = [ci[c] for c in CONST4]; i12 = i4 + [ci[c] for c in TWIST8]
    const_vals = X_int4[0, i4]; assert all(np.unique(X_int4[:, j]).size == 1 for j in i4), 'INT4 상수 열이 상수가 아님'
    res['r2b01_const_vals'] = dict(zip(CONST4, const_vals.tolist()))
    res['r2b01_nunique_int4'] = {c: int(np.unique(X_int4[:, ci[c]]).size) for c in CONST4 + TWIST8}
    res['r2b01_nunique_lumi'] = {c: int(np.unique(X_lumi[:, ci[c]]).size) for c in CONST4 + TWIST8}
    # 열 신호(lumibee 4열 · 뒤틀린 8열, 자기 대 나머지 AUC, max(AUC, 1-AUC))
    auc = {}
    for c in CONST4 + TWIST8:
        v = X_lumi[:, ci[c]]; a53 = roc_auc_score(y == G53, v); af = roc_auc_score(y == GF, v)
        auc[c] = dict(glm53_vs_rest=round(max(a53, 1 - a53), 4), flash_vs_rest=round(max(af, 1 - af), 4))
        if c in CONST4:
            w = X_int4[:, ci[c]]; auc[c]['int4_nunique'] = int(np.unique(w).size)
        pr('auc', c, auc[c])
    res['r2b01_col_auc_lumi'] = auc
    X_fill4 = X_int4.copy(); X_fill4[:, i4] = X_lumi[:, i4]
    X_fillr = X_int4.copy(); X_fillr[:, i12] = X_lumi[:, i12]
    X_lk = X_lumi.copy(); X_lk[:, i4] = const_vals; X_160k = X_160.copy(); X_160k[:, i4] = const_vals
    n = len(y); t0 = time.time()
    if selftest:
        ix = np.flatnonzero(fold == 0)[:300]; jx = np.flatnonzero(fold != 0)[:1000]
        ll = H.fit_pb115(X_fill4[jx], y[jx], [X_fill4[ix]], seeds=(42,))[0]
        pr('selftest fill4 ll', ll.shape, np.isfinite(ll).all(), f'{time.time() - t0:.0f}s'); return None
    LL = {k: np.full((n, 18), np.nan) for k in ('int4_fill4', 'int4_fillr', 'iq3A_kill4')}
    for k in range(5):
        h = fold == k
        if k == 0:  # K0 재현 탐침: H36 int4 fold 0
            rep, = H.fit_pb115(X_int4[~h], y[~h], [X_int4[h]])
            res['K0_int4_repro_fold0_maxabs'] = float(np.abs(rep - LL36['int4'][h]).max()); pr('K0 int4 repro maxabs', res['K0_int4_repro_fold0_maxabs'], flush=True)
        LL['int4_fill4'][h], = H.fit_pb115(X_fill4[~h], y[~h], [X_fill4[h]])
        LL['int4_fillr'][h], = H.fit_pb115(X_fillr[~h], y[~h], [X_fillr[h]])
        LL['iq3A_kill4'][h], = H.fit_pb115(X_lk[~h], y[~h], [X_160k[h]])
        pr(f'fold {k} done {time.time() - t0:.0f}s')
    np.savez_compressed(OUT / 'p0_ll18_h42.npz', ids=tr.id.astype(str).values.astype('U'), labels=np.array(LABELS), fold=fold, **LL)
    allLL = dict(LL36); allLL.update(LL)
    for k in ('iq3_A', 'int4', 'int4_fill4', 'int4_fillr', 'iq3A_kill4'):
        res[f'head_{k}'] = H.head_metrics(allLL[k], y); pr('head', k, res[f'head_{k}'])
    g53, gf = G53, GF
    mass = np.exp(logA[:, g53]) + np.exp(logA[:, gf]); order = np.argsort(-mass, kind='stable'); base = logA.argmax(1)
    arms = {'iq3_A@0.243': ('iq3_A', COVER_A), 'int4@c': ('int4', C_INT4), 'int4_fill4@c': ('int4_fill4', C_INT4),
            'int4_fillr@c': ('int4_fillr', C_INT4), 'iq3A_kill4@0.243': ('iq3A_kill4', COVER_A), 'int4_fill4@0.243': ('int4_fill4', COVER_A)}
    pred = {}
    for nm, (k, c) in arms.items():
        z, _ = H.v1_update(logA, allLL[k], order, c); pred[nm], res[f'arm_{nm}'] = arm_stats(z, y, base); res[f'arm_{nm}']['cover'] = c
        pr('arm', nm, res[f'arm_{nm}'])
    grp = tr.prompt_id.values
    cmp_ = {'MAIN_fill4c_vs_iq3A': ('iq3_A@0.243', 'int4_fill4@c'), 'fillr_c_vs_iq3A': ('iq3_A@0.243', 'int4_fillr@c'),
            'fill4c_vs_int4c': ('int4@c', 'int4_fill4@c'), 'int4c_vs_iq3A(H36 재현)': ('iq3_A@0.243', 'int4@c'),
            'kill4_vs_iq3A': ('iq3_A@0.243', 'iq3A_kill4@0.243'), 'fill4@0.243_vs_iq3A': ('iq3_A@0.243', 'int4_fill4@0.243')}
    for nm, (a_, b_) in cmp_.items():
        res[nm] = paired(y, pred[a_], pred[b_], grp, np.random.RandomState(0)); pr(nm, res[nm])
    hb = {k: res[f'head_{k}']['glm_bin_ba'] for k in ('iq3_A', 'int4', 'int4_fill4', 'int4_fillr', 'iq3A_kill4')}
    calib = dict(iq3A_loss3=res['head_iq3_A']['loss3'], int4_loss3=res['head_int4']['loss3'],
                 iq3A_ok=abs(res['head_iq3_A']['loss3'] - 0.2096) <= 0.010, int4_ok=abs(res['head_int4']['loss3'] - 0.1808) <= 0.010, shuf_H36=+0.0007)
    out = {}
    for arm, key in (('int4_fill4', 'MAIN_fill4c_vs_iq3A'), ('int4_fillr', 'fillr_c_vs_iq3A')):
        m = res[key]; gd = round(hb[arm] - hb['iq3_A'], 4)
        conds = dict(two_sd=m['delta'] >= m['two_sd'], ci_low=m['ci95'][0] > 0, fix_brk=m['fix'] > 1.3 * m['brk'], glm_bin=gd > 0, cover=C_INT4 >= 0.20)
        out[arm] = dict(delta=m['delta'], two_sd=m['two_sd'], ci95=m['ci95'], fix=m['fix'], brk=m['brk'], f=m['f'], glm_bin_ba_delta=gd, conds=conds,
                        verdict='H36 PASS로 바뀜(성능 조건)' if all(conds.values()) else 'H36 그대로(묶음 + 시간 카드)')
    out['cause'] = dict(kill4_glm_bin_delta=round(hb['iq3A_kill4'] - hb['iq3_A'], 4), fill4_minus_int4_glm_bin=round(hb['int4_fill4'] - hb['int4'], 4),
                        fillr_minus_int4_glm_bin=round(hb['int4_fillr'] - hb['int4'], 4))
    out['calib'] = calib
    res['r2b01_verdict_input'] = out
    v = out['int4_fill4']
    pr(f"판정 입력: v21-H42 R2b-01 {v['verdict']} | int4_fill4@{C_INT4} − IQ3-A@0.243 18-way Δ {v['delta']:+.4f} (2SD {v['two_sd']}, 95% {v['ci95']}, 고침 {v['fix']} 망침 {v['brk']}, f {v['f']}) "
       f"| GLM 이진 BA Δ {v['glm_bin_ba_delta']:+.4f} (H36 int4 {hb['int4'] - hb['iq3_A']:+.4f}) | kill4 GLM 이진 Δ {out['cause']['kill4_glm_bin_delta']:+.4f} "
       f"| fillr Δ {out['int4_fillr']['delta']:+.4f} {out['int4_fillr']['verdict']} | loss3 IQ3-A {calib['iq3A_loss3']} INT4 {calib['int4_loss3']} | design 3172fb3")
    return allLL


def lr_gain_order(logA, LLk, y, fold, text_len):
    """둘째 팔: 다항 LR {망침, 그대로, 고침}을 다른 fold의 덮개 1.0 갱신 결과로 맞추고 남긴 fold에 P(고침) − P(망침)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    m3 = H.A.marginal_logodds(LLk, LABELS)
    delta, _ = H.A.compute_hybrid_delta(logA, LLk, LABELS, H.W, H.HREF, hybrid_alpha=H.ALPHA, marg_w=H.MARG_W, marg_href=H.MARG_HREF, ll_m3_override=m3)
    base = logA.argmax(1); new = (logA + delta).argmax(1)
    t = np.where((new == y) & (base != y), 2, np.where((new != y) & (base == y), 0, 1))
    p = np.exp(logA); srt = np.sort(logA, 1)
    F = np.column_stack((p[:, G53] + p[:, GF], np.abs(p[:, G53] - p[:, GF]), srt[:, -1] - srt[:, -2], np.log1p(text_len)))
    score = np.zeros(len(y))
    for k in range(5):
        h = fold == k; sc = StandardScaler().fit(F[~h])
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(F[~h]), t[~h]); pp = lr.predict_proba(sc.transform(F[h])); cl = list(lr.classes_)
        score[h] = (pp[:, cl.index(2)] if 2 in cl else 0) - (pp[:, cl.index(0)] if 0 in cl else 0)
    return np.argsort(-score, kind='stable'), dict(n_fix_full=int((t == 2).sum()), n_brk_full=int((t == 0).sum()))


def r2b03(res, tr, logA, y, fold, ntok, allLL):
    p = np.exp(logA); m = p[:, G53] + p[:, GF]; p3 = np.clip(np.column_stack((1 - m, p[:, G53], p[:, GF])), 1e-12, 1)
    H3 = -(p3 * np.log(p3)).sum(1)
    orders = {'mass': np.argsort(-m, kind='stable'), 'ent3': np.argsort(-H3, kind='stable')}
    tok = np.minimum(ntok, 512) + 1; base = logA.argmax(1); grp = tr.prompt_id.values; n = len(y)
    text_len = tr.text.fillna('').astype(str).str.len().to_numpy()
    out = {}
    for llk, c in (('iq3_full', COVER_A), ('iq3_A', COVER_A), ('int4', C_INT4)):
        od = dict(orders); od['lrgain'], info = lr_gain_order(logA, allLL[llk], y, fold, text_len)
        k = int(round(c * n)); r = dict(cover=c, lr_info=info); pred, zz = {}, {}
        tok_mass = int(tok[od['mass'][:k]].sum())
        for on, o in od.items():
            z, _ = H.v1_update(logA, allLL[llk], o, c); pred[on], st = arm_stats(z, y, base); zz[on] = z
            st['tokens_sel'] = int(tok[o[:k]].sum()); st['tok_ratio_vs_mass'] = round(st['tokens_sel'] / tok_mass, 4)
            st['overlap_with_mass'] = round(len(np.intersect1d(o[:k], od['mass'][:k])) / k, 4); r[on] = st
            pr('r2b03', llk, on, st)
        # 시간 맞춘 팔
        for on in ('ent3', 'lrgain'):
            if r[on]['tok_ratio_vs_mass'] > 1.05:
                ktm = int(np.searchsorted(np.cumsum(tok[od[on]]), tok_mass, side='right')); z, _ = H.v1_update(logA, allLL[llk], od[on], ktm / n)
                pred[on + '_tm'], st = arm_stats(z, y, base); st['cover'] = round(ktm / n, 4); st['tokens_sel'] = int(tok[od[on][:ktm]].sum()); r[on + '_tm'] = st
                pr('r2b03', llk, on + '_tm', st)
        for on in [x for x in pred if x != 'mass']:
            r[f'{on}_vs_mass'] = paired(y, pred['mass'], pred[on], grp, np.random.RandomState(0)); pr('r2b03', llk, f'{on}_vs_mass', r[f'{on}_vs_mass'])
        for on in ('ent3', 'lrgain'):
            mm = r[f'{on}_vs_mass']; tm = r.get(f'{on}_tm_vs_mass', mm); gd = round(r[on]['glm_bin_ba_post'] - r['mass']['glm_bin_ba_post'], 4)
            conds = dict(two_sd=mm['delta'] >= mm['two_sd'], fix_brk=mm['fix'] > 1.3 * mm['brk'], glm_bin=gd >= 0, time_matched=tm['delta'] > 0)
            r[f'{on}_verdict'] = dict(delta=mm['delta'], two_sd=mm['two_sd'], ci95=mm['ci95'], fix=mm['fix'], brk=mm['brk'], f=mm['f'], glm_bin_post_delta=gd,
                                      tm_delta=tm['delta'], conds=conds,
                                      verdict='채택 후보' if all(conds.values()) else ('기각' if mm['delta'] <= 0 else '묶음'))
        out[llk] = r
    res['r2b03'] = out
    v = out['iq3_full']['ent3_verdict']; w = out['iq3_full']['lrgain_verdict']
    pr(f"판정 입력: v21-H42 R2b-03 {v['verdict']} | iq3_full@0.243 ent3 − mass 18-way Δ {v['delta']:+.4f} (2SD {v['two_sd']}, 95% {v['ci95']}, 고침 {v['fix']} 망침 {v['brk']}, f {v['f']}) "
       f"| GLM 이진 BA(갱신 뒤) Δ {v['glm_bin_post_delta']:+.4f} | 시간 맞춘 Δ {v['tm_delta']:+.4f} | 토큰비 {out['iq3_full']['ent3']['tok_ratio_vs_mass']} "
       f"| lrgain Δ {w['delta']:+.4f} {w['verdict']} | iq3_A ent3 Δ {out['iq3_A']['ent3_verdict']['delta']:+.4f} · int4@c ent3 Δ {out['int4']['ent3_verdict']['delta']:+.4f} | design 3172fb3")


def main(selftest=False):
    t0 = time.time()
    tr, logA, y, fold, ids, cols, X_lumi, X_160, X_int4, ntok = load_all(); pr('load ok', f'{time.time() - t0:.0f}s')
    with np.load(ROOT / 'out/v21/H36/p0_ll18.npz', allow_pickle=True) as f:
        assert np.array_equal(f['ids'].astype(str), ids); LL36 = {k: f[k] for k in ('iq3_A', 'iq3_full', 'int4')}
    res = dict(design='3172fb3', base_ba=round(wba(y, logA.argmax(1)), 4))
    allLL = r2b01(res, tr, logA, y, fold, cols, X_lumi, X_160, X_int4, LL36, selftest)
    if selftest:
        r2b03(res, tr, logA, y, fold, ntok, LL36); pr('selftest ok', f'{time.time() - t0:.0f}s'); return
    r2b03(res, tr, logA, y, fold, ntok, allLL)
    json.dump(res, open(LOGD / 'p0_h42.json', 'w'), indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    pr(f'H42 P0 끝 {time.time() - t0:.0f}s')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--selftest', action='store_true'); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); LOGD.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1, user_api='blas'):
        main(a.selftest)
