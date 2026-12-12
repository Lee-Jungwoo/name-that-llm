"""v21-H17 M6 adk_rt (design.md 8장, 67adb0f): logA[F] + 0.5 log p_adk + 0.5 log p_rt, Gemini adk 끔. 판정 3장 그대로."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_h17 as M  # noqa: E402
from scipy.sparse import hstack  # noqa: E402

ADK_OFF = {'gemini'}


def run(logA, y, fold, pid, X, models, texts, shuffle_seed=None):
    predA = logA.argmax(1); pred = predA.copy(); info = {}
    for fam, cols in M.FAMS.items():
        isf = np.isin(y, cols); routed = np.isin(predA, cols); info[fam] = []
        Xf = X.copy()
        if shuffle_seed is not None:
            idx = np.flatnonzero(isf); Xf[idx] = X[np.random.RandomState(shuffle_seed).permutation(idx)]
        pa = None
        if fam not in ADK_OFF:
            vc, vw, clf = models[fam]; pa = clf.predict_proba(hstack([vc.transform(texts), vw.transform(texts)]).tocsr())
        for k in range(5):
            app = np.flatnonzero((fold == k) & routed)
            m = (fold != k) & isf
            hp, C = M.fit_head(Xf[m], np.array([cols.index(v) for v in y[m]]), pid[m])
            s = logA[app][:, cols] + M.W * np.log(hp(Xf[app]) + 1e-9)
            if pa is not None: s = s + M.W * np.log(pa[app] + 1e-9)
            new = np.asarray(cols)[s.argmax(1)]
            ch = int((new != predA[app]).sum()); ok = ch / len(app) <= M.MAXCH
            if ok: pred[app] = new
            info[fam].append(dict(k=k, read=len(app), changed=ch, applied=bool(ok), C=C))
    return pred, info


def main():
    tr, logA, y, fold = M.load_base(); pid = tr.prompt_id.values; texts = tr.text.fillna('').astype(str).values
    S = np.load(M.OUT / 'sty_feats.npz')['S']; assert S.shape == (len(y), 48)
    z = np.load(M.ROOT / 'out/v12/H10/tok_feats.npz', allow_pickle=True)
    X = np.c_[S, M.rel(S, pid), z['X'].astype(np.float64)]
    predA = logA.argmax(1); rs = np.random.RandomState(0)
    p, info = run(logA, y, fold, pid, X, M.adk_heads(), texts)
    r = M.paired(y, predA, p, pid, rs); r['fam'] = M.fam_breakdown(y, predA, p); r['info'] = info
    ps, _ = run(logA, y, fold, pid, X, M.adk_heads(seed_shuffle=7), texts, shuffle_seed=7)
    rsh = M.paired(y, predA, ps, pid, np.random.RandomState(0))
    v = M.verdict(r, rsh)
    line = (f"판정 입력 adk_rt: {v} — Δ {r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] (2 SD {r['two_sd']:.4f}, f {r['f']:.4f}), "
            f"고침 {r['fix']} / 망침 {r['brk']}; 뒤섞음 Δ {rsh['delta']:+.4f}; 무리별 {r['fam']}")
    M.log(line); np.save(M.OUT / 'pred_adk_rt.npy', p)
    (M.OUT / 'res_adk_rt.json').write_text(json.dumps(dict(main=r, shuf=dict(delta=rsh['delta'], fix=rsh['fix'], brk=rsh['brk']), verdict=v, line=line), indent=1, default=str, ensure_ascii=False))


if __name__ == '__main__':
    main()
