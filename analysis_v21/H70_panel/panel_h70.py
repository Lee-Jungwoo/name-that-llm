"""v21-H70 (design 7af2fc8, 결과 전 고정): 외부 판정 패널 2,170행 — 관문 0 · E2 교정 관문 · H19 rcc 예측 · R3e-05.

    OMP_NUM_THREADS=2 PYTHONPATH=out/v21/H70/pylib nice -n 10 .venv/bin/python analysis_v21/H70_panel/panel_h70.py

평가는 ntl_eval.wba · measure_h9.paired(H9 · H50과 같은 bootstrap), 묶음 되찾기는 e2_real.capped_agglo(A infer.py 그대로),
E2는 repro_h50.e2_assign, H19 셀은 out/v21/H19/ds 의 h19core(배포 판 그대로).
"""
import hashlib, json, os, re, sys, time
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
for p in ('tools/eval', 'analysis_v21/H9_ideas2', 'analysis_v21/H11_s10pre/src', 'analysis_v21/H50_noinj', 'out/v21/H19/ds'):
    sys.path.insert(0, str(ROOT / p))
from ntl_eval import LABELS, wba  # noqa: E402
from measure_h9 import paired  # noqa: E402
from e2_real import capped_agglo  # noqa: E402
from repro_h50 import e2_assign  # noqa: E402
import h19core as C  # noqa: E402

DS = str(ROOT / 'out/v21/H19/ds')
PANEL = ROOT / 'out/v21/H70/dl/eval_panels_2170.parquet'; PANEL_SHA = '8225bc90e7ff783683b2efdde3c383435d7ba641ad8cb220a72bfd47265f5f4c'
TRAIN = ROOT / 'data/name-that-llm/train.csv'
POOL20 = ROOT / 'out/v20/T/pool20/ntl_open_pool.parquet'; ADISAK = ROOT / 'out/v20/H18/ds/rows_h18_adisak.parquet'
OUT = ROOT / 'out/v21/H70'; WORK = OUT / 'work'
T0 = time.time(); R = {}
LI = {l: i for i, l in enumerate(LABELS)}
FAM = np.array([C.fam_of(l) or l.split('-')[0] for l in LABELS])


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


def words(t):
    return re.findall(r'\w+', t.lower())


def shingles(t, n):
    w = words(t)
    return {hash(tuple(w[i:i + n])) for i in range(max(len(w) - n + 1, 1))} if w else set()


# ---------------- 관문 0: 가까운 중복 ----------------
def near_dup(panel_texts, train_texts):
    # (a) train 5-gram Jaccard
    P = [shingles(t, 5) for t in panel_texts]; Tr = [shingles(t, 5) for t in train_texts]
    voc = {}
    def mat(S):
        r, c = [], []
        for i, s in enumerate(S):
            for h in s:
                r.append(i); c.append(voc.setdefault(h, len(voc)))
        return r, c
    pr, pc = mat(P); tr_, tc = mat(Tr)
    XP = sparse.csr_matrix((np.ones(len(pr)), (pr, pc)), shape=(len(P), len(voc)))
    XT = sparse.csr_matrix((np.ones(len(tr_)), (tr_, tc)), shape=(len(Tr), len(voc)))
    I = (XP @ XT.T).tocoo(); a = np.array([len(s) for s in P]); b = np.array([len(s) for s in Tr])
    jac = I.data / (a[I.row] + b[I.col] - I.data); best_tr = np.zeros(len(P))
    np.maximum.at(best_tr, I.row, jac)
    log('train 5-gram Jaccard max: >=0.8', int((best_tr >= 0.8).sum()), '>=0.5', int((best_tr >= 0.5).sum()))

    def contain(path, n_rows_note):
        pf = pq.ParquetFile(path); hs = []; exact = set(); n = 0
        for bt in pf.iter_batches(batch_size=20000, columns=['text']):
            for t in bt.column(0).to_pylist():
                t = t or ''; w = words(t); n += 1
                exact.add(hash(' '.join(w)))
                if len(w) >= 8:
                    hs.append(np.fromiter((hash(tuple(w[i:i + 8])) for i in range(len(w) - 7)), dtype=np.int64))
        H = np.unique(np.concatenate(hs)); del hs
        cont = np.zeros(len(panel_texts)); ex = np.zeros(len(panel_texts), bool)
        for i, t in enumerate(panel_texts):
            w = words(t); ex[i] = hash(' '.join(w)) in exact
            if len(w) >= 8:
                q = np.fromiter((hash(tuple(w[j:j + 8])) for j in range(len(w) - 7)), dtype=np.int64); k = np.minimum(np.searchsorted(H, q), len(H) - 1); cont[i] = (H[k] == q).mean()   # 정렬된 H에 이분 탐색(np.isin은 행마다 다시 정렬해 느림)
        log(f'{n_rows_note}: rows {n} uniq8 {len(H)} exact {int(ex.sum())} cont>=0.8 {int((cont >= 0.8).sum())} cont>=0.5 {int((cont >= 0.5).sum())}')
        return ex, cont
    ex_p, c_p = contain(POOL20, 'pool20'); ex_a, c_a = contain(ADISAK, 'adisak')
    dup = (best_tr >= 0.8) | ex_p | (c_p >= 0.8) | ex_a | (c_a >= 0.8)
    return dict(train_j=best_tr, pool_ex=ex_p, pool_c=c_p, adk_ex=ex_a, adk_c=c_a, dup=dup)


# ---------------- 대역 S ----------------
def s_fit(texts, y):
    vc = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), max_features=200000, sublinear_tf=True)
    vw = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), max_features=200000, sublinear_tf=True)
    X = sparse.hstack([vc.fit_transform(texts), vw.fit_transform(texts)]).tocsr()
    m = LogisticRegression(C=10, class_weight='balanced', max_iter=3000).fit(X, y)
    return lambda t: C_lsm(m.decision_function(sparse.hstack([vc.transform(t), vw.transform(t)]).tocsr()), m.classes_)


def C_lsm(d, classes):
    out = np.full((d.shape[0], len(LABELS)), -1e9); out[:, classes] = d
    out = out - out.max(1, keepdims=True); return out - np.log(np.exp(out).sum(1, keepdims=True))


def gte(texts):
    v = TfidfVectorizer(sublinear_tf=True, stop_words='english', min_df=2, max_df=0.05)
    Xc = v.fit_transform(texts); return np.unique(capped_agglo((Xc @ Xc.T).toarray(), 18, 0.15), return_inverse=True)[1]


def struct(G, y):
    sz = np.bincount(G); multi = np.flatnonzero(sz >= 2)
    dupg = sum(len(np.unique(y[G == g])) < sz[g] for g in multi)
    return dict(rows=int(len(G)), groups=int(len(sz)), multi=int(len(multi)), rows_in_multi=int(sz[multi].sum()),
                size_hist={int(k): int(v) for k, v in zip(*np.unique(sz, return_counts=True))}, dup_label_groups=int(dupg))


def main():
    os.makedirs(WORK, exist_ok=True)
    h = hashlib.sha256(PANEL.read_bytes()).hexdigest(); assert h == PANEL_SHA, h
    pn = pd.read_parquet(PANEL); tr = pd.read_csv(TRAIN)
    log('panel', pn.shape, 'sha ok; train', tr.shape)
    ptext = pn.text.fillna('').astype(str).values; ttext = tr.text.fillna('').astype(str).values
    y_tr = tr.model.map(LI).values; y_pn_all = pn.model.map(LI).values; assert not np.isnan(y_pn_all.astype(float)).any()

    # 관문 0-1
    nd = near_dup(ptext, ttext); keep = ~nd['dup']
    R['near_dup'] = dict(train_j08=int((nd['train_j'] >= 0.8).sum()), pool20_exact=int(nd['pool_ex'].sum()), pool20_c08=int((nd['pool_c'] >= 0.8).sum()),
                         pool20_c05=int((nd['pool_c'] >= 0.5).sum()), adisak_exact=int(nd['adk_ex'].sum()), adisak_c08=int((nd['adk_c'] >= 0.8).sum()),
                         adisak_c05=int((nd['adk_c'] >= 0.5).sum()), union=int(nd['dup'].sum()), share=round(float(nd['dup'].mean()), 4),
                         by_split={s: int(nd['dup'][pn.split.values == s].sum()) for s in sorted(pn.split.unique())})
    log('near dup', R['near_dup'])
    pn = pn[keep].reset_index(drop=True); ptext = ptext[keep]; y = y_pn_all[keep].astype(int)
    fam_rows = {f: int((FAM[y] == f).sum()) for f in ('gpt', 'gemini', 'claude', 'glm', 'kimi', 'qwen3.8')}
    R['fam_rows'] = fam_rows; R['split_rows'] = pn.split.value_counts().to_dict()
    bgrp = (pn.split + '::' + pn.group.astype(str)).values

    # 대역 S: train prompt 묶음 5-fold OOF
    t1 = time.time(); oof = np.zeros((len(tr), len(LABELS)))
    for k, (a, b) in enumerate(GroupKFold(5).split(ttext, y_tr, tr.prompt_id.astype(str).values)):
        oof[b] = s_fit(ttext[a], y_tr[a])(ttext[b]); log(f'S fold {k} BA so far rows {len(b)}')
    ba_tr = wba(y_tr, oof.argmax(1)); f_all = s_fit(ttext, y_tr); Sp = f_all(ptext); ba_pn = wba(y, Sp.argmax(1))
    ba_split = {s: round(wba(y[pn.split.values == s], Sp[pn.split.values == s].argmax(1)), 4) for s in sorted(pn.split.unique())}
    fam_acc_tr = float((FAM[oof.argmax(1)] == FAM[y_tr]).mean()); fam_acc_pn = float((FAM[Sp.argmax(1)] == FAM[y]).mean())
    R['S'] = dict(train_oof_ba=round(ba_tr, 4), panel_ba=round(ba_pn, 4), gap=round(ba_pn - ba_tr, 4), panel_ba_by_split=ba_split,
                  fam_acc_train=round(fam_acc_tr, 4), fam_acc_panel=round(fam_acc_pn, 4), sec=round(time.time() - t1, 1))
    log('S', R['S'])
    g0 = dict(near_dup=R['near_dup']['share'] < 0.10, fam60=all(fam_rows[f] >= 60 for f in ('gpt', 'gemini', 'claude', 'glm')), form=abs(ba_pn - ba_tr) <= 0.10)
    R['gate0'] = dict(g0, verdict='PASS' if all(g0.values()) else 'FAIL'); log('gate0', R['gate0'])

    # 묶음 되찾기(Gte) · 구조
    t2 = time.time(); G = gte(ptext)
    rs = np.random.RandomState(200); pid = tr.prompt_id.astype(str).values
    ix = np.concatenate([rs.choice(np.flatnonzero(pid == p), 3, replace=False) for p in np.unique(pid)]); Gt = gte(ttext[ix])
    gtrue = np.unique(bgrp, return_inverse=True)[1]
    R['struct'] = dict(panel_gte=struct(G, y), panel_true=struct(gtrue, y), train_F0_gte=struct(Gt, y_tr[ix]), sec=round(time.time() - t2, 1))
    log('struct', R['struct'])

    # 교정 관문: E2 (LB −0.020)
    old = Sp.argmax(1)
    e2 = paired(y, old, e2_assign(Sp, G), bgrp); e2t = paired(y, old, e2_assign(Sp, gtrue), bgrp)
    e2_tr = paired(y_tr[ix], oof[ix].argmax(1), e2_assign(oof[ix], Gt), pid[ix])
    v = 'REPRO' if e2['delta'] <= -e2['two_sd'] else ('OPPOSITE' if e2['delta'] >= e2['two_sd'] else 'NEUTRAL')
    R['E2'] = dict(panel_gte=e2, panel_true_groups=e2t, train_F0_ref=e2_tr, verdict=v); log('E2', R['E2'])

    # H19 rcc (S 위) + K0 코드 일치
    os.chdir(WORK); t3 = time.time()
    S_tr, T_tr, A_tr, _ = C.features_for(list(ttext), DS, log=log)
    ref = np.load(Path(DS) / 'h19_ref.npz')
    k0 = dict(sty=float(np.abs(S_tr - ref['S']).max()), tok=float(np.abs(T_tr - ref['T']).max()),
              adk=max(float(np.abs(A_tr[f] - ref[f'adk_{f}']).max()) for f in C.ADK_FAMS))
    k0['ok'] = bool(max(k0.values()) <= 1e-6); R['K0'] = k0; log('K0', k0)
    S_p, T_p, A_p, tm = C.features_for(list(ptext), DS, log=log)
    adk, rt, meta = C.load_heads(DS)
    cur = np.array(LABELS, dtype=object)[old]
    new_lab, info = C.decide(Sp, LABELS, cur, S_p, T_p, G, A_p, rt, meta)
    new = np.array([LI[l] for l in new_lab])
    R['H19'] = dict(panel=paired(y, old, new, bgrp), info=info, sec=round(time.time() - t3, 1), k0_ok=k0['ok'])
    log('H19 rcc', R['H19'])

    # R3e-05: siblings GPT 무리 안
    X = np.c_[S_p, C.rel(S_p, G), T_p]; cls = meta['classes']['gpt']; cols = np.array([LI[c] for c in cls])
    m = (pn.split.values == 'siblings_550') & (FAM[y] == 'gpt')
    lr_ = np.log(C.lr_proba(X[m], rt['gpt']) + 1e-9); la = np.log(A_p['gpt'][m] + 1e-9); sg = Sp[m][:, cols]
    old5 = cols[sg.argmax(1)]; new5 = cols[(sg + 0.25 * (lr_ + la)).argmax(1)]
    r5 = paired(y[m], old5, new5, bgrp[m])
    alone = dict(S=round(wba(y[m], old5), 4), rt=round(wba(y[m], cols[lr_.argmax(1)]), 4), adk=round(wba(y[m], cols[la.argmax(1)]), 4),
                 rt_adk=round(wba(y[m], cols[(lr_ + la).argmax(1)]), 4))
    mt = FAM[y_tr] == 'gpt'; Xt = np.c_[S_tr, C.rel(S_tr, pid), T_tr]
    lrt = np.log(C.lr_proba(Xt[mt], rt['gpt']) + 1e-9); lat = np.log(A_tr['gpt'][mt] + 1e-9); sgt = oof[mt][:, cols]
    alone_tr = dict(S_oof=round(wba(y_tr[mt], cols[sgt.argmax(1)]), 4), rt_insample=round(wba(y_tr[mt], cols[lrt.argmax(1)]), 4),
                    adk=round(wba(y_tr[mt], cols[lat.argmax(1)]), 4),
                    step_on_S_oof=paired(y_tr[mt], cols[sgt.argmax(1)], cols[(sgt + 0.25 * (lrt + lat)).argmax(1)], pid[mt]))
    v5 = 'KEEP' if r5['delta'] >= 0.01 else ('CLOSE' if r5['delta'] < 0 else 'NEUTRAL')
    R['R3e05'] = dict(rows=int(m.sum()), panel=r5, alone_panel=alone, train_ref=alone_tr, verdict=v5); log('R3e-05', R['R3e05'])

    # R3e-02: 행 수만
    gm = FAM[y] == 'gemini'
    R['R3e02'] = dict(g37=int((y == LI['gemini-3.7-flash']).sum()), g38=int((y == LI['gemini-3.8-flash']).sum()),
                      by_source=pn[gm & np.isin(y, [LI['gemini-3.7-flash'], LI['gemini-3.8-flash']])].groupby(['source', 'model']).size().astype(int).to_dict())
    R['R3e02']['by_source'] = {f'{a}|{b}': v for (a, b), v in R['R3e02']['by_source'].items()}
    log('R3e-02 rows', R['R3e02'])

    R['sec_total'] = round(time.time() - T0, 1)
    json.dump(R, open(OUT / 'panel_h70.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    h19 = R['H19']['panel']
    log(f"판정 입력 v21-H70: 관문0 {R['gate0']['verdict']} (중복 {R['near_dup']['share']:.3f}, S BA train OOF {R['S']['train_oof_ba']} · 패널 {R['S']['panel_ba']} 차 {R['S']['gap']:+.4f}) | "
        f"E2 교정 {v}: 패널 Δ {e2['delta']:+.4f} {e2['ci95']} {e2['fix']}/{e2['brk']} 2SD {e2['two_sd']} (LB −0.020) | 등록: 전체 눈금 불가(CPU 짝 1개) | "
        f"H19 rcc 패널 Δ {h19['delta']:+.4f} {h19['ci95']} {h19['fix']}/{h19['brk']} K0 {'ok' if k0['ok'] else 'DIFF'} | "
        f"R3e-05 {v5}: GPT 무리 안 Δ {r5['delta']:+.4f} {r5['ci95']} {r5['fix']}/{r5['brk']} ({R['R3e05']['rows']}행) | R3e-02 출력 없음(GPU)")
    log('== H70 DONE ==')


if __name__ == '__main__':
    main()
