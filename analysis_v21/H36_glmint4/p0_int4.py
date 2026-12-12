"""v21-H36 P0: A의 V1(IQ3 GGUF · test 160토큰)을 GLM-5.3 INT4 층 스트림(512토큰) 판으로 바꾸면 A 근사 OOF 18-way BA가 오르는지.
design.md(결과 전 71d9db5) 3 · 4 · 5장. A V1 모듈(A 셀 29 `prefix_variant_stage.py`, out/v21/H36/amods)의 함수를 그대로 부름.
    PYTHONPATH=<lightgbm> nice -n 10 .venv/bin/python analysis_v21/H36_glmint4/p0_int4.py [--selftest]
"""
import json, sys, time, argparse
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm'))
sys.path.insert(1, str(ROOT / 'out/v21/H36/amods'))
sys.path.append(str(ROOT / 'out/v21/H29/kmods'))  # kirilltym paired_reader(teddy 160토큰 흔적 → 115열), 읽기만
from judge_h20 import load_base, paired, LABELS  # noqa: E402
from ntl_eval import wba  # noqa: E402
import prefix_variant_stage as A  # noqa: E402  (A 셀 29 바이트 그대로)
from threadpoolctl import threadpool_limits  # noqa: E402

PB = ROOT / 'out/v20/H5/pb115_public'; SID = ROOT / 'out/v21/H29/ext/sidd'; TED = ROOT / 'out/v21/H29/ext/teddy'
OUT = ROOT / 'out/v21/H36'; LOGD = ROOT / 'analysis_v21/H36_glmint4/logs'
# A 셀 31 · ll_model 값(design 4장, 사후 선택 없음)
W, HREF, ALPHA, MARG_W, MARG_HREF, MAX_COVER = 1.5, 0.5692304418233374, 0.50, 1.2, 0.90, 0.40
COVER_A = 0.243  # A 실효 덮개(v21-H8)
N_TE = 4053  # A 985글 / 0.243
# kirilltym INT4 판 상수(design 5장)
TOKEN_LIMIT, STREAM_PLAN, FIT_RESERVE, PLEN, MAXTOK = 184_000, 1450.0, 145.0, 29, 512
FLASH_FIXED, FLASH_ROW = 638.4, 0.01172  # A V1_COST
GLM_FIXED, GLM_ROW = 1325.7, 0.019489
WINDOW = 2.10 * 3600


def fit_pb115(Xtr, y, Xte, seeds=(42, 1042, 2042)):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    import lightgbm as lgb
    sc = StandardScaler().fit(Xtr); a, b = sc.transform(Xtr), [sc.transform(x) for x in Xte]
    lr = LogisticRegression(C=0.025, max_iter=1000).fit(a, y)
    gb = [lgb.LGBMClassifier(objective='multiclass', num_class=18, n_estimators=220, learning_rate=0.03, num_leaves=15, min_child_samples=25,
                             subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0, random_state=s, verbose=-1, n_jobs=1).fit(a, y) for s in seeds]
    return [np.log(np.clip(0.55 * lr.predict_proba(x) + 0.45 * np.mean([g.predict_proba(x) for g in gb], 0), 1e-8, 1.0)) for x in b]


def read_traces(name, ids):
    with np.load(TED / f'{name}_prefix_scores.npz', allow_pickle=False) as f:
        v, o = f['scores'], f['offsets']; assert np.array_equal(f['ids'].astype(str), ids)
        return [v[a:min(a + 160, b)] for a, b in zip(o, o[1:])]


def ledger(ntok_ord, n):
    """design 5장: train 길이(질량 순)를 test 규모로 늘려 INT4 덮개 c_int4와 V1 시간."""
    s = N_TE / n
    load = np.cumsum(ntok_ord + 1) * s
    flash = 1.25 * (FLASH_FIXED + FLASH_ROW * np.cumsum(ntok_ord + PLEN) * s)
    ok = (load <= TOKEN_LIMIT) & (STREAM_PLAN + FIT_RESERVE + flash <= WINDOW)
    k = int(np.count_nonzero(ok)); k = min(k, int(MAX_COVER * n))
    t_total = STREAM_PLAN + FIT_RESERVE + float(flash[k - 1])
    return dict(c_int4=round(k / n, 4), rows_train=k, texts_test_est=int(round(k * s)), tokens_test_est=int(load[k - 1]),
                t_int4_s=STREAM_PLAN, t_fit_s=FIT_RESERVE, t_flash512_s=round(float(flash[k - 1])), t_total_s=round(t_total), t_total_h=round(t_total / 3600, 3),
                window_A_h=2.10, saved_h=round(2.10 - t_total / 3600, 3), s_per_text_int4=round(STREAM_PLAN / (k * s), 3))


def a_ledger(ntok160_ord, n):
    """참고: A 상수로 지금 IQ3 160토큰 판이 창 2.10h에 덮는 비율(행 = 토큰 + prefix 30)."""
    s = N_TE / n; cum = np.cumsum(ntok160_ord + 30) * s
    fits = 1.1 * (FLASH_FIXED + GLM_FIXED + (FLASH_ROW + GLM_ROW) * cum) <= WINDOW - 180
    return dict(cover_A_model=round(min(int(fits.sum()), int(MAX_COVER * n)) / n, 4))


def v1_update(logA, ll18, order, cover):
    """A prefix_variant_stage main()의 갱신 꼴 그대로(선택 · hybrid delta · ramp)."""
    n = len(logA); n_sel = int(round(cover * n)); sel_rows = np.sort(order[:n_sel])
    pos = np.empty(n, int); pos[order] = np.arange(n)
    sel = np.zeros(n, bool); sel[sel_rows] = True
    ll = ll18[sel]; m3 = A.marginal_logodds(ll, LABELS)
    delta, info = A.compute_hybrid_delta(logA, ll, LABELS, W, HREF, hybrid_alpha=ALPHA, marg_w=MARG_W, marg_href=MARG_HREF, ll_m3_override=m3)
    ramp = np.clip((pos[sel] / n - .30) / .10, 0., 1.)
    if np.any(ramp):
        delta = delta + .10 * ramp[:, None] * (info['w3'] * m3 - info['w18'] * ll)
    z = logA.copy(); z[sel] = logA[sel] + delta
    return z, info


def head_metrics(ll18, y):
    g53, gf = LABELS.index('glm-5.3'), LABELS.index('glm-5.3-flash'); n = len(y)
    p = np.exp(ll18); p = p / p.sum(1, keepdims=True); other = 1 - p[:, g53] - p[:, gf]
    act = np.where(y == g53, 0, np.where(y == gf, 1, 2)); p3 = np.column_stack((p[:, g53], p[:, gf], other))
    loss3 = float(-np.log(np.clip(p3[np.arange(n), act], 1e-12, 1)).mean())
    fam = act != 2
    bin_pred = np.where(ll18[fam, g53] >= ll18[fam, gf], 0, 1)
    glm_bin_ba = float(0.5 * ((bin_pred[act[fam] == 0] == 0).mean() + (bin_pred[act[fam] == 1] == 1).mean()))
    return dict(loss3=round(loss3, 5), glm_bin_ba=round(glm_bin_ba, 4), glm_family_auc=round(float(roc_auc_score(fam, 1 - other)), 5),
                sibling_auc=round(float(roc_auc_score(act[fam] == 0, (ll18[:, g53] - ll18[:, gf])[fam])), 5), head_ba18=round(wba(y, ll18.argmax(1)), 4))


def main(selftest=False):
    t0 = time.time()
    tr, logA, y, fold = load_base(); ids = tr.id.astype(str).values; n = len(y)
    spec = json.loads((PB / 'spec.json').read_text()); cols = spec['features_54'] + spec['features_61']
    frames = {t: pd.read_csv(PB / f'{t}_features.csv', dtype={'id': str}).set_index('id') for t in ('flash', 'glm53')}
    X_lumi = np.column_stack((A.build_54_matrix(frames, ids, spec['features_54'], spec['diff_features']),
                              pd.read_parquet(PB / 'paired_token_features.parquet').loc[ids, spec['features_61']].to_numpy(float)))
    from paired_reader import paired_matrix
    X_160 = paired_matrix(read_traces('glm53flash', ids), read_traces('glm53', ids), tr.text.values, spec)
    fr = pd.read_parquet(SID / 'pb_train_int4_d9.parquet'); fr.index = fr['id'].astype(str)
    X_int4 = fr.loc[ids, cols].to_numpy(float); ntok = fr.loc[ids, 'glm53:n_tok'].to_numpy(int)
    assert X_lumi.shape == X_160.shape == X_int4.shape == (n, 115) and np.isfinite(X_int4).all()
    print('shapes ok', X_lumi.shape, f'{time.time() - t0:.0f}s', flush=True)
    g53, gf = LABELS.index('glm-5.3'), LABELS.index('glm-5.3-flash')
    mass = np.exp(logA[:, g53]) + np.exp(logA[:, gf]); order = np.argsort(-mass, kind='stable')
    led = ledger(ntok[order], n); led.update(a_ledger(np.minimum(ntok[order], 160), n)); c_int4 = led['c_int4']
    print('ledger', led, flush=True)
    res = dict(design='71d9db5', ledger=led, base_ba=round(wba(y, logA.argmax(1)), 4))
    if selftest:
        ix = np.flatnonzero(fold == 0)[:400]; jx = np.flatnonzero(fold != 0)[:1200]
        ll = fit_pb115(X_int4[jx], y[jx], [X_int4[ix]], seeds=(42,))[0]
        print('selftest ll', ll.shape, np.isfinite(ll).all(), head_metrics(np.vstack([ll] * 1), y[ix]) if len(set(y[ix])) > 2 else ''); return
    perm = np.random.RandomState(1).permutation(n); X_shuf = X_int4[perm]
    LL = {k: np.full((n, 18), np.nan) for k in ('iq3_A', 'iq3_full', 'int4', 'shuf')}
    for k in range(5):
        h = fold == k
        LL['iq3_A'][h], LL['iq3_full'][h] = fit_pb115(X_lumi[~h], y[~h], [X_160[h], X_lumi[h]])
        LL['int4'][h], = fit_pb115(X_int4[~h], y[~h], [X_int4[h]])
        LL['shuf'][h], = fit_pb115(X_shuf[~h], y[~h], [X_shuf[h]])
        print(f'fold {k} done {time.time() - t0:.0f}s', flush=True)
    np.savez_compressed(OUT / 'p0_ll18.npz', ids=ids, labels=np.array(LABELS), fold=fold, **LL)
    for k, v in LL.items():
        res[f'head_{k}'] = head_metrics(v, y); print('head', k, res[f'head_{k}'], flush=True)
    arms = {'iq3_A@0.243': ('iq3_A', COVER_A), 'int4@c': ('int4', c_int4), 'iq3_full@0.243': ('iq3_full', COVER_A),
            'iq3_A@0.40': ('iq3_A', 0.40), 'int4@0.40': ('int4', 0.40), 'int4@0.243': ('int4', COVER_A), 'shuf@c': ('shuf', c_int4)}
    pred, Z = {}, {}
    for nm, (k, c) in arms.items():
        z, info = v1_update(logA, LL[k], order, c); pred[nm] = z.argmax(1); Z[nm] = z
        res[f'arm_{nm}'] = dict(cover=c, ba=round(wba(y, pred[nm]), 4), changed_vs_base=int((pred[nm] != logA.argmax(1)).sum()),
                               glm_recall=[round(float((pred[nm][y == c_] == c_).mean()), 4) for c_ in (g53, gf)], tp18=round(info['tp18'], 4), w18=round(info['w18'], 4))
        print('arm', nm, res[f'arm_{nm}'], flush=True)
    np.savez_compressed(OUT / 'p0_logits.npz', ids=ids, labels=np.array(LABELS), y=y, fold=fold, base=logA, **{k.replace('@', '_at_'): v for k, v in Z.items()})
    base = logA.argmax(1); rs = np.random.RandomState(0); grp = tr.prompt_id.values
    res['MAIN_int4c_vs_iq3A'] = paired(y, pred['iq3_A@0.243'], pred['int4@c'], grp, rs)
    for a_, b_ in (('iq3_A@0.243', 'int4@0.243'), ('iq3_A@0.40', 'int4@0.40'), ('iq3_full@0.243', 'int4@c')):
        res[f'{b_}_vs_{a_}'] = paired(y, pred[a_], pred[b_], grp, rs)
    for nm in ('iq3_A@0.243', 'int4@c', 'shuf@c'):
        res[f'{nm}_vs_base'] = paired(y, base, pred[nm], grp, rs)
    m = res['MAIN_int4c_vs_iq3A']
    calib = dict(iq3_full_loss3=res['head_iq3_full']['loss3'], int4_loss3=res['head_int4']['loss3'],
                 iq3_ok=abs(res['head_iq3_full']['loss3'] - 0.2096) <= 0.010, int4_ok=abs(res['head_int4']['loss3'] - 0.1808) <= 0.010,
                 shuf_ok=res['shuf@c_vs_base']['delta'] <= 0)
    glm_bin_d = round(res['head_int4']['glm_bin_ba'] - res['head_iq3_A']['glm_bin_ba'], 4)
    valid = calib['iq3_ok'] and calib['int4_ok'] and calib['shuf_ok']
    p = valid and m['delta'] >= m['two_sd'] and m['ci95'][0] > 0 and m['fix'] > 1.3 * m['brk'] and glm_bin_d > 0 and c_int4 >= 0.20
    verdict = ('대리 무효(미결)' if not valid else 'PASS' if p else '기각' if (m['delta'] <= 0 or c_int4 < 0.20) else '묶음 후보')
    res['verdict_input'] = dict(calib=calib, glm_bin_ba_delta=glm_bin_d, c_int4=c_int4, delta=m['delta'], two_sd=m['two_sd'], ci95=m['ci95'],
                                fix=m['fix'], brk=m['brk'], verdict=verdict)
    json.dump(res, open(LOGD / 'p0_int4.json', 'w'), indent=1, ensure_ascii=False)
    print(f"판정 입력: v21-H36 P0 {verdict} | INT4@{c_int4} − IQ3-A@0.243 18-way Δ {m['delta']:+.4f} (2SD {m['two_sd']}, 95% {m['ci95']}, 고침 {m['fix']} 망침 {m['brk']}, f {m['f']}) "
          f"| GLM 이진 BA Δ {glm_bin_d:+.4f} | loss3 IQ3-full {calib['iq3_full_loss3']} INT4 {calib['int4_loss3']} | 섞음 Δ {res['shuf@c_vs_base']['delta']:+.4f} "
          f"| V1 {led['t_total_h']}h (A 2.10h) | design 71d9db5", flush=True)
    print(f'H36 P0 끝 {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--selftest', action='store_true'); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); LOGD.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1, user_api='blas'):
        main(a.selftest)
