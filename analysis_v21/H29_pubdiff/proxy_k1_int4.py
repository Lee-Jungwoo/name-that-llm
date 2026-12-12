"""v21-H29 K1 대리: GLM 우도 판독기 IQ3(+160 토큰 읽기) → INT4(d9) 교체가 A 근사 OOF 위 18-way BA를 바꾸는지.
design.md 덧붙임 1(결과 전 0d97283). kirilltym 모듈(out/v21/H29/kmods, Apache 2.0)의 predict_pb115 · compute_hybrid_delta · paired_matrix를 그대로 부름.
    PYTHONPATH=<lightgbm target> nice -n 10 .venv/bin/python analysis_v21/H29_pubdiff/proxy_k1_int4.py
"""
import json, sys, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import softmax, log_softmax
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm'))
sys.path.append(str(ROOT / 'out/v21/H29/kmods'))
from judge_h20 import load_base, paired, LABELS  # noqa
from threadpoolctl import threadpool_limits
import v1_stage as vs  # noqa
from paired_reader import paired_matrix  # noqa

PB = ROOT / 'out/v20/H5/pb115_public'; SID = ROOT / 'out/v21/H29/ext/sidd'; TED = ROOT / 'out/v21/H29/ext/teddy'
OUT = ROOT / 'analysis_v21/H29_pubdiff/logs'
ALPHA, COVER, MARG_W, MARG_HREF = 0.55, 0.40, 1.2, 0.90
LL = json.load(open(ROOT / 'out/v21/H29/kmods/ll_model.json')); W, HREF = LL['W'], LL['entropy_ref']


def read_traces(name, ids):
    with np.load(TED / f'{name}_prefix_scores.npz', allow_pickle=False) as f:
        v, o = f['scores'], f['offsets']; assert np.array_equal(f['ids'].astype(str), ids)
        return [v[a:min(a + 160, b)] for a, b in zip(o, o[1:])]


def main():
    tr, logA, y, fold = load_base()
    ids = tr.id.astype(str).values; n = len(y)
    spec = json.loads((PB / 'spec.json').read_text()); cols = spec['features_54'] + spec['features_61']
    frames = {t: pd.read_csv(PB / f'{t}_features.csv', dtype={'id': str}).set_index('id') for t in ('flash', 'glm53')}
    x54 = vs.build_54_matrix(frames, ids, spec['features_54'], spec['diff_features'])
    x61 = pd.read_parquet(PB / 'paired_token_features.parquet').loc[ids, spec['features_61']].to_numpy(float)
    X_iq3 = np.column_stack((x54, x61))
    X_iq3_160 = paired_matrix(read_traces('glm53flash', ids), read_traces('glm53', ids), tr.text.values, spec)
    fr = pd.read_parquet(SID / 'pb_train_int4_d9.parquet'); fr.index = fr['id'].astype(str) if 'id' in fr else fr.index.astype(str)
    X_int4 = fr.loc[ids, cols].to_numpy(float)
    print('shapes', X_iq3.shape, X_iq3_160.shape, X_int4.shape, flush=True)
    g53, gf = LABELS.index('glm-5.3'), LABELS.index('glm-5.3-flash')
    pA = np.exp(logA); mass = pA[:, g53] + pA[:, gf]
    order = np.argsort(-mass, kind='stable'); pos = np.empty(n, int); pos[order] = np.arange(n)
    sel = pos < int(round(COVER * n)); frac = pos[sel] / n; ramp = np.clip((frac - 0.30) / 0.10, 0, 1)
    res = {'base_ba': None, 'sel_rows': int(sel.sum())}
    preds = {}
    for name, Xtr, Xrd in (('iq3_160', X_iq3, X_iq3_160), ('iq3_full', X_iq3, X_iq3), ('int4', X_int4, X_int4)):
        ll18 = np.full((n, 18), np.nan)
        for k in range(5):
            h = fold == k
            ll18[h] = vs.predict_pb115(Xtr[~h], y[~h], Xrd[h], 18)
        p = np.exp(ll18); other = np.delete(p, [g53, gf], 1).sum(1)
        act = np.where(y == g53, 0, np.where(y == gf, 1, 2)); prob = np.column_stack((p[:, g53], p[:, gf], other)) / p.sum(1, keepdims=True)
        loss3 = float(-np.log(np.clip(prob[np.arange(n), act], 1e-12, 1)).mean())
        fam = act != 2
        auc = float(roc_auc_score(fam, 1 - other / p.sum(1))); pair_auc = float(roc_auc_score(act[fam] == 0, (ll18[:, g53] - ll18[:, gf])[fam]))
        llsel = ll18[sel]
        delta, info = vs.compute_hybrid_delta(logA, llsel, LABELS, W, HREF, hybrid_alpha=ALPHA, marg_w=MARG_W, marg_href=MARG_HREF)
        ev = info['w3'] * vs.marginal_logodds(llsel, LABELS) - info['w18'] * llsel
        delta = delta + 0.10 * ramp[:, None] * ev
        z = logA.copy(); z[sel] += delta; pr = z.argmax(1); preds[name] = pr
        glm_rec = [float((pr[y == c] == c).mean()) for c in (g53, gf)]
        res[name] = dict(loss3=round(loss3, 5), glm_family_auc=round(auc, 5), sibling_auc=round(pair_auc, 5), tp18=round(info['tp18'], 4), w18=round(info['w18'], 4),
                         changed_vs_base=int((pr != logA.argmax(1)).sum()), glm_recall=[round(r, 4) for r in glm_rec])
        print(name, res[name], flush=True)
    base = logA.argmax(1)
    from ntl_eval import wba
    res['base_ba'] = round(wba(y, base), 4)
    rs = np.random.RandomState(0); groups = tr.prompt_id.values
    for nm in ('iq3_160', 'iq3_full', 'int4'): res[f'{nm}_vs_base'] = paired(y, base, preds[nm], groups, rs)
    res['MAIN_int4_vs_iq3_160'] = paired(y, preds['iq3_160'], preds['int4'], groups, rs)
    res['int4_vs_iq3_full'] = paired(y, preds['iq3_full'], preds['int4'], groups, rs)
    # 섞은 라벨 대조: int4 특징의 행을 섞어(특징-라벨 연결 끊음) 같은 갱신 → Δ ≤ 0 이어야 함
    perm = np.random.RandomState(1).permutation(n); Xs = X_int4[perm]; ll18 = np.full((n, 18), np.nan)
    for k in range(5):
        h = fold == k; ll18[h] = vs.predict_pb115(Xs[~h], y[~h], Xs[h], 18)
    llsel = ll18[sel]; delta, info = vs.compute_hybrid_delta(logA, llsel, LABELS, W, HREF, hybrid_alpha=ALPHA, marg_w=MARG_W, marg_href=MARG_HREF)
    z = logA.copy(); z[sel] += delta; res['shuffled_int4_vs_base'] = paired(y, base, z.argmax(1), groups, rs)
    m = res['MAIN_int4_vs_iq3_160']
    res['verdict_input'] = dict(pass_=bool(m['delta'] >= m['two_sd'] and m['ci95'][0] > 0 and m['fix'] > 1.3 * m['brk'] and res['shuffled_int4_vs_base']['delta'] <= 0))
    json.dump(res, open(OUT / 'proxy_k1_int4.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    with threadpool_limits(limits=2, user_api='blas'):
        main()
