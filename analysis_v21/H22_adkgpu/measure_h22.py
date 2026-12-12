"""v21-H22 판정(design.md, 결과 전 커밋): H17 M6 틀에서 adisak n-gram head를 GPU 인코더 head(DeBERTa-v3-large, adisak만 학습)로 바꿈.

  주 판 g6: A 무리 F 행만 argmax_{c∈F} logA[c] + 0.5·log p_rt[c] + 0.5·log p_gpu[c]  (Gemini는 GPU head 없음 → rt만, M6와 같음)
  뒤섞음 대조: rt 특징 행 · GPU 확률 행을 정답 무리 안에서 뒤섞음(시드 7)
  참고(판정 아님): g3 GPU head만(W 0.5 · 0.25), g6 W 0.25 · 1.0, 작은 묶음 rel(m 2 · 3 · 6) W 0.5 · 0.25, head 단독 무리 안 BA, (--with_adk) rt + gpu + adk 셋.

  OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python analysis_v21/H22_adkgpu/measure_h22.py out/v21/H22/enc [--with_adk] > analysis_v21/H22_adkgpu/logs/measure.log
  .venv/bin/python analysis_v21/H22_adkgpu/measure_h22.py --selftest     # 무작위 · 정답 누설 로짓으로 판정 길 점검
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H17_resid'))
import measure_h17 as M  # noqa: E402  (load_base · fit_head · paired · rel · verdict · FAMS · LABELS)

OUT = ROOT / 'out/v21/H22'; OUT.mkdir(parents=True, exist_ok=True)
K1_DELTA = 0.0119          # H17 M6 adk_rt 판정 판(W 0.5) Δ — result.md 06b9676
MARGIN = 0.003             # 카드: K1 대리보다 +0.003 이상
GPU_OFF = {'gemini'}       # GPU head는 GPT · Claude · GLM만 학습


def gpu_probs(lg12, classes):
    """12열 로짓 → 무리마다 그 무리 열 softmax(ntl LABELS 무리 열 순서)."""
    classes = [str(c) for c in classes]; P = {}
    for fam, cols in M.FAMS.items():
        if fam in GPU_OFF: continue
        j = [classes.index(M.LABELS[c]) for c in cols]
        z = lg12[:, j].astype(np.float64); z = z - z.max(1, keepdims=True); e = np.exp(z); P[fam] = e / e.sum(1, keepdims=True)
    return P


def run(logA, y, fold, pid, X, P, w_rt=0.5, w_g=0.5, shuffle_seed=None):
    predA = logA.argmax(1); pred = predA.copy(); info = {}
    for fam, cols in M.FAMS.items():
        isf = np.isin(y, cols); routed = np.isin(predA, cols); info[fam] = []
        Xf = None if X is None else X.copy(); pg = P.get(fam)
        if shuffle_seed is not None:
            idx = np.flatnonzero(isf); perm = np.random.RandomState(shuffle_seed).permutation(idx)
            if Xf is not None: Xf[idx] = X[perm]
            if pg is not None: pg = pg.copy(); pg[idx] = P[fam][perm]
        for k in range(5):
            app = np.flatnonzero((fold == k) & routed)
            if len(app) == 0: continue
            s = logA[app][:, cols].copy(); C = None
            if Xf is not None and w_rt:
                m = (fold != k) & isf
                hp, C = M.fit_head(Xf[m], np.array([cols.index(v) for v in y[m]]), pid[m]); s += w_rt * np.log(hp(Xf[app]) + 1e-9)
            if pg is not None and w_g: s += w_g * np.log(pg[app] + 1e-9)
            new = np.asarray(cols)[s.argmax(1)]
            ch = int((new != predA[app]).sum()); ok = ch / len(app) <= M.MAXCH
            if ok: pred[app] = new
            info[fam].append(dict(k=k, read=len(app), changed=ch, applied=bool(ok), C=C))
    return pred, info


def judge(logA, y, fold, pid, X, P, **kw):
    predA = logA.argmax(1); p, info = run(logA, y, fold, pid, X, P, **kw)
    r = M.paired(y, predA, p, pid, np.random.RandomState(0)); r['fam'] = M.fam_breakdown(y, predA, p); r['info'] = info
    return r, p


def short(r):
    return {k: r[k] for k in ('delta', 'ci95', 'two_sd', 'fix', 'brk')}


def head_alone(P, y):
    r = {}
    for fam, pg in P.items():
        cols = M.FAMS[fam]; m = np.isin(y, cols); hp = pg[m].argmax(1); yy = np.array([cols.index(v) for v in y[m]])
        r[fam] = round(float(np.mean([(hp[yy == i] == i).mean() for i in range(len(cols))])), 4)
    return r


def final_verdict(r, rsh, curve, meta):
    base = M.verdict(r, rsh)        # H17 판정 3장(Δ ≥ 2SD ∧ 아래 끝 > 0 ∧ 고침 > 1.3 망침 ∧ Δ − 뒤섞음 ≥ 2SD)
    if base == 'PASS' and r['delta'] >= K1_DELTA + MARGIN:
        return 'PASS'
    st = meta.get('state', {}); short_run = bool(st.get('stopped_early')) or st.get('total', 0) < st.get('planned', 0)
    rise = None
    if curve and len(curve) >= 2:
        rise = curve[-1]['official']['mean'] - curve[-2]['official']['mean']
    if short_run and rise is not None and rise > 0.02:
        return f'미결(예산 부족: 마지막 1/4 공식 무리 안 BA +{rise:.4f})'
    if base == 'PASS':
        return f'묶음(H17 문턱 PASS지만 Δ < K1 {K1_DELTA} + {MARGIN})'
    return base


def main(enc_dir, with_adk=False):
    tr, logA, y, fold = M.load_base(); pid = tr.prompt_id.values; predA = logA.argmax(1)
    z = np.load(Path(enc_dir) / 'train_logits.npz', allow_pickle=True)
    assert (z['ids'].astype(str) == tr.id.astype(str).values).all(), 'train_logits id 순서'
    P = gpu_probs(z['logits'], z['classes'])
    curve = json.loads((Path(enc_dir) / 'curve.json').read_text()) if (Path(enc_dir) / 'curve.json').exists() else []
    meta = json.loads((Path(enc_dir) / 'meta.json').read_text()) if (Path(enc_dir) / 'meta.json').exists() else {}
    S = np.load(ROOT / 'out/v21/H17/sty_feats.npz')['S']; T = np.load(ROOT / 'out/v12/H10/tok_feats.npz', allow_pickle=True)['X'].astype(np.float64)
    X = np.c_[S, M.rel(S, pid), T]
    r0, _ = judge(logA, y, fold, pid, X, P, w_rt=0.0, w_g=0.0)
    assert r0['delta'] == 0 and r0['fix'] == 0 and r0['brk'] == 0, r0
    M.log('selfcheck W=0 Δ 0 OK')
    res = dict(head_alone_gpu=head_alone(P, y), curve_last=curve[-1] if curve else None, meta_state=meta.get('state'))
    M.log('head alone within BA (official rows)', res['head_alone_gpu'])
    r, p = judge(logA, y, fold, pid, X, P)
    rsh, _ = judge(logA, y, fold, pid, X, P, shuffle_seed=7)
    v = final_verdict(r, rsh, curve, meta)
    res['g6'] = dict(main=r, shuf=dict(delta=rsh['delta'], fix=rsh['fix'], brk=rsh['brk']), verdict=v)
    np.save(OUT / 'pred_g6.npy', p)
    line = (f"판정 입력 H22 g6(rt + GPU head, W 0.5): {v} — Δ {r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] (2 SD {r['two_sd']:.4f}, f {r['f']:.4f}), "
            f"고침 {r['fix']} / 망침 {r['brk']}; 뒤섞음 Δ {rsh['delta']:+.4f}; K1 대리 {K1_DELTA:+.4f} 대비 {r['delta'] - K1_DELTA:+.4f}; 무리별 {r['fam']}")
    M.log(line); res['line'] = line
    ref = {}
    for nm, kw in [('g6_W0.25', dict(w_rt=0.25, w_g=0.25)), ('g6_W1.0', dict(w_rt=1.0, w_g=1.0)),
                   ('g3_W0.5', dict(w_rt=0.0, w_g=0.5)), ('g3_W0.25', dict(w_rt=0.0, w_g=0.25))]:
        ref[nm] = short(judge(logA, y, fold, pid, X, P, **kw)[0]); M.log('ref', nm, ref[nm])
    for m in (2, 3, 6):
        rs = np.random.RandomState(m); g = np.empty(len(y), dtype=object)
        for pp in np.unique(pid):
            rows = rs.permutation(np.flatnonzero(pid == pp))
            for s in range(0, len(rows), m): g[rows[s:s + m]] = f'{pp}_{s}'
        Xm = np.c_[S, M.rel(S, g.astype(str)), T]
        for w in (0.5, 0.25):
            ref[f'small_m{m}_W{w}'] = short(judge(logA, y, fold, pid, Xm, P, w_rt=w, w_g=w)[0]); M.log('ref', f'small_m{m}_W{w}', ref[f'small_m{m}_W{w}'])
    if with_adk:
        from scipy.sparse import hstack
        texts = tr.text.fillna('').astype(str).values; models = M.adk_heads(); PA = {}
        for fam, (vc, vw, clf) in models.items():
            if fam != 'gemini': PA[fam] = clf.predict_proba(hstack([vc.transform(texts), vw.transform(texts)]).tocsr())
        k1 = short(judge(logA, y, fold, pid, X, PA)[0]); ref['k1_repro_adk_rt_W0.5'] = k1
        M.log('K1 재현(같은 코드에 n-gram head, 기대 Δ +0.0119)', k1, 'OK' if abs(k1['delta'] - K1_DELTA) < 0.0006 else '!! 어긋남')
        P3 = {f: np.exp(0.5 * np.log(P[f] + 1e-9) + 0.5 * np.log(PA[f] + 1e-9)) for f in P}   # 두 head 더함 = 각 W 0.5
        ref['g6_plus_adk_W0.5'] = short(judge(logA, y, fold, pid, X, P3, w_rt=0.5, w_g=1.0)[0]); M.log('ref g6_plus_adk_W0.5', ref['g6_plus_adk_W0.5'])
        res['head_alone_adk'] = head_alone(PA, y)
    res['ref'] = ref
    (OUT / 'res_h22.json').write_text(json.dumps(res, indent=1, default=str, ensure_ascii=False))
    M.log('done')


def selftest():
    tr, logA, y, fold = M.load_base(); pid = tr.prompt_id.values
    classes = [l for f in ('gpt', 'claude', 'glm') for l in M.LABELS if l.startswith(f)]
    S = np.load(ROOT / 'out/v21/H17/sty_feats.npz')['S']; T = np.load(ROOT / 'out/v12/H10/tok_feats.npz', allow_pickle=True)['X'].astype(np.float64)
    X = np.c_[S, M.rel(S, pid), T]
    rnd = np.random.RandomState(3).randn(len(y), 12)
    orc = rnd.copy()
    for i, v in enumerate(y):
        if M.LABELS[v] in classes: orc[i, classes.index(M.LABELS[v])] += 2.0
    for nm, lg in (('random', rnd), ('oracle', orc)):
        P = gpu_probs(lg, classes)
        r, _ = judge(logA, y, fold, pid, None, P, w_rt=0.0, w_g=0.5); rsh, _ = judge(logA, y, fold, pid, None, P, w_rt=0.0, w_g=0.5, shuffle_seed=7)
        M.log('selftest g3', nm, short(r), 'shuf', rsh['delta'], final_verdict(r, rsh, [], {}))
    r0, _ = judge(logA, y, fold, pid, X, gpu_probs(rnd, classes), w_rt=0.0, w_g=0.0)
    assert r0['delta'] == 0; M.log('selftest W=0 OK')


if __name__ == '__main__':
    if sys.argv[1:] == ['--selftest']: selftest()
    else: main(sys.argv[1], with_adk='--with_adk' in sys.argv)
