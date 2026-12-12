"""v21-H28 CPU 대리(design.md 4f952a3). 같은 회사 LM 우도 24통계 → 무리 안 · 짝 안 결정(H17 decide_all 꼴).

    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 10 .venv/bin/python analysis_v21/H28_famlik/measure_h28.py <yuna_dir>
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm')); sys.path.insert(0, str(ROOT / 'tools/eval'))
from judge_h20 import load_base, fit_head, paired  # noqa: E402
from ntl_eval import LABELS, wba  # noqa: E402

OUT = ROOT / 'out/v21/H28'; OUT.mkdir(parents=True, exist_ok=True)
W, MAXCH = 0.5, 0.25
T0 = time.time()
L = {l: i for i, l in enumerate(LABELS)}


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


def load_feats(ydir, tag, ids):
    d = pd.read_csv(Path(ydir) / f'{tag}_features.csv').drop_duplicates('id').set_index('id')
    X = d.reindex(ids).values.astype(np.float64)
    avail = np.isfinite(X).all(1)
    X[~avail] = 0.0
    X[~np.isfinite(X)] = 0.0
    return X, avail


def partners(y, predA, c, k=2):
    C = np.zeros((18, 18), int)
    np.add.at(C, (y, predA), 1)
    s = C[c] + C[:, c]; s[c] = -1
    return [int(j) for j in np.argsort(-s, kind='stable')[:k]]


def decide_set(logA, y, fold, pid, cols, X, avail, w=W, shuffle_seed=None, base_pred=None):
    """S = cols. A argmax ∈ S ∧ 특징 있는 행만 다시 고름. 반환 18-way 예측, 칸 정보."""
    predA = logA.argmax(1); pred = predA.copy() if base_pred is None else base_pred.copy(); info = []
    iss = np.isin(y, cols) & avail; routed = np.isin(predA, cols) & avail
    Xf = X.copy()
    if shuffle_seed is not None:
        idx = np.flatnonzero(iss); Xf[idx] = X[np.random.RandomState(shuffle_seed).permutation(idx)]
    for k in range(5):
        app = np.flatnonzero((fold == k) & routed)
        if len(app) == 0: continue
        m = (fold != k) & iss
        hp, C = fit_head(Xf[m], np.array([cols.index(v) for v in y[m]]), pid[m]); ph = hp(Xf[app])
        new = np.asarray(cols)[(logA[app][:, cols] + w * np.log(ph + 1e-9)).argmax(1)]
        ch = int((new != predA[app]).sum()); ok = ch / len(app) <= MAXCH
        if ok: pred[app] = new
        info.append(dict(k=k, read=int(len(app)), changed=ch, applied=bool(ok), C=C))
    return pred, info


def head_alone(y, fold, pid, cols, X, avail):
    """정답이 S인 행에서 head 단독 무리 안 BA(교차 맞춤)."""
    iss = np.isin(y, cols) & avail; pr = np.full(len(y), -1)
    for k in range(5):
        te = np.flatnonzero((fold == k) & iss); m = (fold != k) & iss
        hp, _ = fit_head(X[m], np.array([cols.index(v) for v in y[m]]), pid[m]); pr[te] = np.asarray(cols)[hp(X[te]).argmax(1)]
    idx = np.flatnonzero(iss)
    return round(float(np.mean([(pr[idx][y[idx] == c] == c).mean() for c in cols])), 4)


def within_ba(y, pred, cols, avail):
    m = np.isin(y, cols) & avail
    return round(float(np.mean([(pred[m][y[m] == c] == c).mean() for c in cols])), 4)


def main(ydir):
    tr, logA, y, fold = load_base(); pid = tr.prompt_id.values; ids = tr.id.astype(str).values
    predA = logA.argmax(1); rs = lambda: np.random.RandomState(0)
    log('base BA', round(wba(y, predA), 4))
    F = {t: load_feats(ydir, t, ids) for t in ('gemma12b', 'q3_8b', 'q3_4b', 'q35_2b', 'llama8b', 'kimi_k3')}
    for t, (X, a) in F.items(): log('feats', t, X.shape, 'avail', int(a.sum()))
    gem = [L[l] for l in LABELS if l.startswith('gemini')]
    gpt = [L[l] for l in LABELS if l.startswith('gpt')]
    qwn = [L['qwen3.8-max']] + partners(y, predA, L['qwen3.8-max'])
    kim = [L['kimi-k3']] + partners(y, predA, L['kimi-k3'])
    sets = dict(gem=gem, qwn=qwn, kim=kim, gpt=gpt)
    log('sets', {k: [LABELS[c] for c in v] for k, v in sets.items()})
    # 자기 대조 W = 0
    p0, _ = decide_set(logA, y, fold, pid, gem, F['gemma12b'][0], F['gemma12b'][1], w=0.0)
    r0 = paired(y, predA, p0, pid, rs()); assert r0['delta'] == 0 and r0['fix'] == 0 and r0['brk'] == 0, r0
    log('selfcheck W=0 Δ 0 OK')
    k1 = np.load(ROOT / 'out/v21/H17/pred_adk_rt.npy') if (ROOT / 'out/v21/H17/pred_adk_rt.npy').exists() else None
    fixA_k1 = set(np.flatnonzero((k1 == y) & (predA != y))) if k1 is not None else set()

    plan = [('gem', 'gemma12b', 'llama8b'), ('qwn', 'q3_8b', 'llama8b'), ('kim', 'kimi_k3', 'llama8b')]
    refs_extra = [('qwn', 'q3_4b'), ('qwn', 'q35_2b'), ('gpt', 'llama8b'), ('gpt', 'q3_8b'), ('gpt', 'gemma12b'), ('gem', 'q3_8b')]
    res = {}
    for card, ft, ct in plan:
        cols = sets[card]; X, av = F[ft]
        if card == 'kim': avc = av & F[ct][1]; av = avc
        else: avc = F[ct][1]
        p, info = decide_set(logA, y, fold, pid, cols, X, av); r = paired(y, predA, p, pid, rs())
        psh, _ = decide_set(logA, y, fold, pid, cols, X, av, shuffle_seed=7); rsh = paired(y, predA, psh, pid, rs())
        pc, _ = decide_set(logA, y, fold, pid, cols, F[ct][0], avc); rc = paired(y, predA, pc, pid, rs())
        rw = {w: paired(y, predA, decide_set(logA, y, fold, pid, cols, X, av, w=w)[0], pid, rs())['delta'] for w in (0.25, 1.0)}
        ha, hc = head_alone(y, fold, pid, cols, X, av), head_alone(y, fold, pid, cols, F[ct][0], avc)
        d, sd2 = r['delta'], r['two_sd']
        ok = d >= sd2 and r['ci95'][0] > 0 and r['fix'] > 1.3 * r['brk'] and (d - rsh['delta']) >= sd2 and d > rc['delta']
        v = 'PASS' if ok else ('FAIL' if (d <= 0 or d <= rc['delta']) else '묶음')
        fixes = set(np.flatnonzero((p == y) & (predA != y)))
        res[card] = dict(set=[LABELS[c] for c in cols], feat=ft, main=r, info=info, shuf=dict(delta=rsh['delta'], fix=rsh['fix'], brk=rsh['brk']),
                         ctrl=dict(feat=ct, delta=rc['delta'], fix=rc['fix'], brk=rc['brk'], ci95=rc['ci95']), ref_w=rw,
                         head_alone_within=ha, head_alone_ctrl=hc, within_A=within_ba(y, predA, cols, av), within_new=within_ba(y, p, cols, av),
                         rows_changed=int((p != predA).sum()), overlap_fix_k1=len(fixes & fixA_k1), verdict=v)
        np.save(OUT / f'pred_{card}.npy', p)
        line = (f"판정 입력 {card}({ft}): {v} — Δ {d:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] (2 SD {sd2:.4f}, f {r['f']:.4f}), 고침 {r['fix']} / 망침 {r['brk']}; "
                f"뒤섞음 Δ {rsh['delta']:+.4f}; 대조 {ct} Δ {rc['delta']:+.4f} ({rc['fix']}/{rc['brk']}); W 0.25 {rw[0.25]:+.4f} · 1.0 {rw[1.0]:+.4f}; "
                f"head 단독 {ha} vs 대조 {hc} vs A 무리 안 {res[card]['within_A']}; 바뀐 행 {res[card]['rows_changed']}; K1 고침 겹침 {res[card]['overlap_fix_k1']}/{r['fix']}")
        res[card]['line'] = line; log(line); log('  칸', info)
    for card, ft in refs_extra:
        cols = sets[card]; X, av = F[ft]
        p, info = decide_set(logA, y, fold, pid, cols, X, av); r = paired(y, predA, p, pid, rs())
        ha = head_alone(y, fold, pid, cols, X, av)
        res[f'ref_{card}_{ft}'] = dict(delta=r['delta'], ci95=r['ci95'], two_sd=r['two_sd'], fix=r['fix'], brk=r['brk'], head_alone=ha, within_A=within_ba(y, predA, cols, av), info=info)
        log(f"참고 {card}({ft}): Δ {r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] 2 SD {r['two_sd']:.4f}, 고침 {r['fix']} / 망침 {r['brk']}, head 단독 {ha} vs A {within_ba(y, predA, cols, av)}")
    # C5 all: gem → qwn → kim 차례로 덮음
    p = predA.copy(); pc = predA.copy()
    for card, ft, ct in plan:
        cols = sets[card]; X, av = F[ft]; avc = F[ct][1]
        if card == 'kim': av = av & avc; avc = av
        pk, _ = decide_set(logA, y, fold, pid, cols, X, av); m = np.isin(predA, cols) & av; p[m] = pk[m]
        qk, _ = decide_set(logA, y, fold, pid, cols, F[ct][0], avc); m = np.isin(predA, cols) & avc; pc[m] = qk[m]
    r = paired(y, predA, p, pid, rs()); rc = paired(y, predA, pc, pid, rs())
    res['all'] = dict(main=r, ctrl=dict(delta=rc['delta'], fix=rc['fix'], brk=rc['brk']))
    log(f"판정 입력 all: Δ {r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] (2 SD {r['two_sd']:.4f}), 고침 {r['fix']} / 망침 {r['brk']}; Llama 대조 Δ {rc['delta']:+.4f} ({rc['fix']}/{rc['brk']})")
    (OUT / 'res_h28.json').write_text(json.dumps(res, indent=1, default=str, ensure_ascii=False))
    log('done')


if __name__ == '__main__':
    main(sys.argv[1])
