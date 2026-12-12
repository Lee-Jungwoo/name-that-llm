"""v21-H6 CPU P0: 패널 데이터 전이 대리 (design.md 3장, 문턱 결과 전 a2e5b29).

    nice -n 10 .venv/bin/python analysis_v21/H6_clmdata/proxy.py gpt   > analysis_v21/H6_clmdata/logs/proxy_gpt.log
    (gpt · claude · gemini 하나씩; 결과 proxy_<fam>.json)

외부 글(pool 판 20 패널 P, adisak 패널 A)로만 무리 안 판별기를 맞추고, 공식 train 무리 정답 행의 무리 안 BA를 잰다.
공식 글은 학습에 쓰지 않음. 평가 wba = tools/eval/ntl_eval.wba.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/eval')); sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm'))
from ntl_eval import LABELS, wba  # noqa: E402
import judge_h20 as J  # noqa: E402

FAMS = {'gpt': ['gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra'],
        'claude': ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5'],
        'gemini': ['gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash'],
        'g55kimi': ['gpt-5.5', 'kimi-k3']}  # 무리 밖 짝(카드 4 참고, 결과 전 23:0x 더함; 문턱은 design 3장 그대로)
NCH = 2000
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


def panels(df, keys, ms):
    q = df[df.model.isin(ms)]
    n = q.groupby(keys).model.transform('nunique')
    return q[n >= 2]


def feats(tr_txt):
    vw = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), min_df=3, max_features=200_000, sublinear_tf=True, lowercase=True)
    vc = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=5, max_features=200_000, sublinear_tf=True, lowercase=False)
    Xw = vw.fit_transform(tr_txt); Xc = vc.fit_transform(tr_txt)
    return (vw, vc), hstack([Xw, Xc]).tocsr()


def boot(y, a, b, groups, n=2000, seed=0):
    rs = np.random.RandomState(seed); G = np.unique(groups); idx = {g: np.where(groups == g)[0] for g in G}; ds = []
    for _ in range(n):
        r = np.concatenate([idx[g] for g in rs.choice(G, len(G))]); ds.append(wba(y[r], b[r]) - wba(y[r], a[r]))
    return float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5)), float(np.mean(np.array(ds) > 0))


def main(fam):
    ms = FAMS[fam]; li = np.array([LABELS.index(m) for m in ms])
    pool = pd.read_parquet(ROOT / 'data/aug_pairs/open_pool_20261130/ntl_open_pool.parquet',
                           columns=['text', 'model', 'prompt_group', 'source_dataset', 'flag_kb_proxy_after_ruling', 'max_cos_train', 'max_sim_train_prompt'])
    pool = pool[(~pool.flag_kb_proxy_after_ruling.fillna(False).astype(bool)) & (pool.max_cos_train.fillna(0) < 0.3) & (pool.max_sim_train_prompt.fillna(0) < 0.3)]
    P = panels(pool, ['source_dataset', 'prompt_group'], ms)[['text', 'model']]
    ad = pd.read_parquet(ROOT / 'out/v20/H18/ds/rows_h18_adisak.parquet', columns=['text', 'model', 'prompt_group'])
    A = panels(ad, ['prompt_group'], ms)[['text', 'model']]
    log(fam, 'P rows', len(P), P.model.value_counts().to_dict()); log(fam, 'A rows', len(A), A.model.value_counts().to_dict())

    tr, base_eq, y, fold = J.load_base()
    R = {n: np.load(ROOT / f'out/v20/H7/kaushik_ref/judge_{n}/{n}_oof_B0.npz', allow_pickle=True) for n in J.READERS}
    Aw = J.lsm(3.0 * J.lsm(R['q14v5']['logits'].astype(float)) + 2.0 * J.lsm(R['q8v5']['logits'].astype(float)) + 1.0 * J.lsm(R['ll8v5']['logits'].astype(float)))
    rows = np.where(np.isin(y, li))[0]
    yy = y[rows]; groups = tr.prompt_id.values[rows]; ev_txt = tr.text.fillna('').str[:NCH].values[rows]
    ref = li[Aw[rows][:, li].argmax(1)]
    out = {'fam': fam, 'n_eval': int(len(rows)), 'n_P': int(len(P)), 'n_A': int(len(A)),
           'ref_Aw_within_BA': wba(yy, ref)}
    log(fam, f'eval rows {len(rows)}; A_w(3/2/1) 무리 안 강제 BA {out["ref_Aw_within_BA"]:.4f}')

    preds = {}
    for name, D in [('P', P), ('P+A', pd.concat([P, A])), ('A', A)]:
        txt = D.text.fillna('').str[:NCH].values; lab = np.array([LABELS.index(m) for m in D.model])
        (vw, vc), X = feats(txt); log(fam, name, 'X', X.shape)
        clf = LinearSVC(C=0.5, class_weight='balanced', max_iter=3000).fit(X, lab)
        Xe = hstack([vw.transform(ev_txt), vc.transform(ev_txt)]).tocsr()
        sc = clf.decision_function(Xe); cls = clf.classes_
        pred = np.where(sc > 0, cls[1], cls[0]) if sc.ndim == 1 else cls[sc.argmax(1)]; preds[name] = pred  # 이진이면 1차원
        out[f'BA_{name}'] = wba(yy, pred)
        log(fam, f'{name}: 무리 안 BA {out[f"BA_{name}"]:.4f}')
    for b in ['P+A', 'A']:
        lo, hi, pp = boot(yy, preds['P'], preds[b], groups)
        fix = int(((preds['P'] != yy) & (preds[b] == yy)).sum()); brk = int(((preds['P'] == yy) & (preds[b] != yy)).sum())
        out[f'd_{b}'] = {'delta': out[f'BA_{b}'] - out['BA_P'], 'ci95': [lo, hi], 'p_pos': pp, 'fix': fix, 'break': brk}
        log(fam, f'Δ({b} − P) {out[f"BA_{b}"] - out["BA_P"]:+.4f} [{lo:+.4f}, {hi:+.4f}] P(>0) {pp:.3f} 고침 {fix} / 망침 {brk}')
    d = out['d_P+A']['delta']; lo = out['d_P+A']['ci95'][0]
    out['verdict'] = 'PASS' if (d >= 0.020 and lo > 0) else ('FAIL' if d <= 0 else '약함')
    log(fam, f'== 판정 입력 (v21-H6 대리 {fam}): BA P {out["BA_P"]:.4f} → P+A {out["BA_P+A"]:.4f} | Δ {d:+.4f} 구간 아래 {lo:+.4f} | {out["verdict"]} ==')
    out['sec'] = time.time() - T0
    json.dump(out, open(ROOT / f'analysis_v21/H6_clmdata/proxy_{fam}.json', 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main(sys.argv[1])
