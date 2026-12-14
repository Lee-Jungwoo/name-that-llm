"""v22-H7 judge (design 4장, ff81248; thresholds fixed before results).

① T_4053 / 4,053 <= 0.15 s/row PASS, > 0.296 FAIL; T_4053 = T_setup*r + sum_l max(read_l, c_l*r), c_l = wall_l - wait_l, r = 4053/2699.
② successful attempt OOM-free and RAM peak < 26 GiB.
③ honest L20 probe qwen3.8-max vs rest AUC (B0 fold; per fold: standardize -> PCA 32 -> LR C 0.1 on fold != j) >= 0.88 PASS, < 0.78 FAIL.
Reference (not judged): (a) L06/L12/L18 AUC, (b) row bootstrap 95 % of the L20 AUC, (c) honest 18-class probe (PCA 18 -> multinomial
LR C 0.1) added to proxy B OOF log-probs (v21-H34, BA 0.7109) with w chosen inside folds, (e) layer time breakdown.

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I -W ignore analysis_v22/H7_qwen24t/judge_h7.py [--dir out/v22/H7/kernel_out/h7] [--self-test]
"""
import argparse, contextlib, io, json, runpy, sys
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
N_TEST, N_TRAIN = 4053, 2699
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(ROOT / 'analysis_v21/H34_r3readers/measure_h34.py'))
B, y, LABELS, tr, fold, wba = (ns[k] for k in ('B', 'y', 'LABELS', 'tr', 'fold', 'wba'))
LABELS = list(LABELS); QW = LABELS.index('qwen3.8-max'); IDS = tr.id.astype(str).tolist()
assert abs(wba(y, B.argmax(1)) - 0.7109) <= 0.001


def honest_bin(P, rows):
    s = np.full(len(y), np.nan)
    for j in range(5):
        fit = rows & (fold != j); app = rows & (fold == j)
        sc = StandardScaler().fit(P[fit]); pc = PCA(32, random_state=0).fit(sc.transform(P[fit]))
        lr = LogisticRegression(C=0.1, max_iter=3000).fit(pc.transform(sc.transform(P[fit])), (y[fit] == QW).astype(int))
        s[app] = lr.decision_function(pc.transform(sc.transform(P[app])))
    return s


def honest_18(P, rows):
    z = np.full((len(y), 18), np.nan)
    for j in range(5):
        fit = rows & (fold != j); app = rows & (fold == j)
        sc = StandardScaler().fit(P[fit]); pc = PCA(18, random_state=0).fit(sc.transform(P[fit]))
        lr = LogisticRegression(C=0.1, max_iter=5000).fit(pc.transform(sc.transform(P[fit])), y[fit])
        o = np.full((app.sum(), 18), -30.0); o[:, lr.classes_] = lr.decision_function(pc.transform(sc.transform(P[app])))
        z[app] = o - o.mean(1, keepdims=True)
    return z


def boot_auc(t, s, n=2000):
    rs = np.random.RandomState(0); v = []
    for _ in range(n):
        i = rs.randint(0, len(t), len(t))
        if 0 < t[i].sum() < len(i):
            v.append(roc_auc_score(t[i], s[i]))
    return [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])]


def fuse(rows, pr):
    grid = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]; out = B.astype(np.float64).copy(); ws = []
    for j in range(5):
        a = rows & (fold != j); b = rows & (fold == j)
        w = max(grid, key=lambda w: ((B[a] + w * pr[a]).argmax(1) == y[a]).mean() - 1e-9 * w); ws.append(w); out[b] = B[b] + w * pr[b]
    c0 = B[rows].argmax(1) == y[rows]; c1 = out[rows].argmax(1) == y[rows]; d = (c1.astype(float) - c0.astype(float))
    rs = np.random.RandomState(0); bs = [d[rs.randint(0, len(d), len(d))].mean() for _ in range(2000)]
    q = y[rows] == QW
    return dict(ws=ws, acc0=round(float(c0.mean()), 4), acc1=round(float(c1.mean()), 4), d=round(float(d.mean()), 4),
                ci=[round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])], fixes=int((~c0 & c1).sum()), breaks=int((c0 & ~c1).sum()),
                d_qwen=round(float(d[q].mean()), 4), ba0=round(float(wba(y[rows], B[rows].argmax(1))), 4),
                ba1=round(float(wba(y[rows], out[rows].argmax(1))), 4))


def timing(rep):
    L = rep['layers']; r = N_TEST / rep['rows']; done = len(L)
    per = [max(l['read_s'], (l['wall_s'] - l['wait_s']) * r) for l in L]
    body = sum(per) * (21 / done)
    t4053 = rep['t_setup'] * r + body
    ndev = len(rep.get('devices', [0, 0]))
    t2x = rep['t_setup'] * r + sum(max(l['read_s'], (l['wall_s'] - l['wait_s']) * r / 2) for l in L) * (21 / done) if ndev == 1 else None
    return dict(ndev=ndev, T4x2_conv_s_row=round(t2x / N_TEST, 4) if t2x else None, T_pass=rep['T_pass'], s_row_raw=round(rep['T_pass'] / rep['rows'], 4), T_4053=round(t4053, 1), s_row_4053=round(t4053 / N_TEST, 4),
                extrapolated_layers=done < 21, r=round(r, 4), sum_read=round(sum(l['read_s'] for l in L), 1),
                sum_wait=round(sum(l['wait_s'] for l in L), 1), sum_wall=round(sum(l['wall_s'] for l in L), 1),
                attn=[round(sum(l['dev'][d]['attn_s'] for l in L), 1) for d in range(len(L[0]['dev']))],
                moe=[round(sum(l['dev'][d]['moe_s'] for l in L), 1) for d in range(len(L[0]['dev']))])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dir', default=str(ROOT / 'out/v22/H7/kernel_out/h7')); ap.add_argument('--self-test', action='store_true')
    a = ap.parse_args(); d = Path(a.dir); tag = 'selftest_' if a.self_test else ''
    if a.self_test:                                   # synthetic: random features + a qwen direction, fake timing
        rs = np.random.RandomState(1); P = {}
        for k, s in (('L06', 0.2), ('L12', 0.5), ('L18', 0.8), ('L20', 1.0)):
            X = rs.randn(N_TRAIN, 256); X[:, 0] += s * (y == QW) * 2.5; X[:, 1:19] += np.eye(18)[y][:, :18] * s; P[k] = X
        ids = np.array(IDS)
        rep = dict(rows=N_TRAIN, T_pass=700.0, t_setup=40.0, layers=[dict(layer=i, read_s=11.0, wait_s=1.0, wall_s=30.0, dev=[dict(attn_s=10, moe_s=19)] * 2)
                                                                    for i in range(21)], ram_peak_gib=20.0, vram_peak_gib=[11, 11])
        summ = dict(attempts=[dict(k=0, rc=0, oom=False, report={})])
    else:
        z = np.load(d / 'pooled.npz'); ids = z['ids'].astype(str); P = {k: z[k].astype(np.float32) for k in z.files if k.startswith('L')}
        summ = json.loads((d / 'summary.json').read_text()); k = summ['attempts'][-1]['k']
        rep = json.loads((d / f'report_{k}.json').read_text())
    pos = {s: i for i, s in enumerate(IDS)}; ix = np.array([pos[s] for s in ids])
    rows = np.zeros(len(y), bool); rows[ix] = True
    Pf = {k: np.full((len(y), v.shape[1]), np.nan, np.float32) for k, v in P.items()}
    for k, v in P.items():
        Pf[k][ix] = v
    res = dict(rows=int(rows.sum()), qwen_rows=int((y[rows] == QW).sum()), layers=sorted(P))
    t = timing(rep); res['timing'] = t
    c1 = 'PASS' if t['s_row_4053'] <= 0.15 else ('FAIL' if t['s_row_4053'] > 0.296 else 'mid')
    last = summ['attempts'][-1]; ram = rep.get('ram_peak_gib', 99)
    c2 = 'PASS' if (last['rc'] == 0 and not last['oom'] and ram < 26) else ('FAIL' if all(x['oom'] for x in summ['attempts']) else 'mid')
    res['resources'] = dict(attempts=[(x['k'], x['rc'], x['oom']) for x in summ['attempts']], ram_peak_gib=ram, vram_peak_gib=rep.get('vram_peak_gib'),
                            fp32_redo=rep.get('fp32_redo'), pinned=rep.get('pinned'), read_gbps=rep.get('read_gbps'), h2d_gb=rep.get('h2d_gb'))
    deep = 'L20' if 'L20' in P else sorted(P)[-1]
    tq = (y[rows] == QW).astype(int); aucs = {}
    for k in sorted(P):
        s = honest_bin(Pf[k], rows); aucs[k] = round(float(roc_auc_score(tq, s[rows])), 4)
        if k == deep:
            s_deep = s
    res['auc'] = aucs; res['auc_ci_' + deep] = boot_auc(tq, s_deep[rows])
    a3 = aucs[deep]
    c3 = 'PASS' if a3 >= 0.88 else ('FAIL' if a3 < 0.78 else 'mid')
    if deep != 'L20' and c3 == 'PASS':
        c3 = 'mid(not L20)'
    res['fusion_' + deep] = fuse(rows, honest_18(Pf[deep], rows))
    verdict = 'PASS' if (c1, c2, c3) == ('PASS', 'PASS', 'PASS') else ('FAIL' if 'FAIL' in (c1, c2, c3) else '부분')
    res.update(c1=c1, c2=c2, c3=c3, verdict=verdict)
    fu = res['fusion_' + deep]
    dv = f" [기기 {t['ndev']}{', T4×2 환산(참고) ' + str(t['T4x2_conv_s_row']) + ' s/행' if t['ndev'] == 1 else ''}]"
    line = (f"판정 입력(v22-H7{' SELFTEST' if a.self_test else ''}): ① T_4053 {t['T_4053']} s = {t['s_row_4053']} s/행{dv}"
            f"{' (층 외삽)' if t['extrapolated_layers'] else ''} (날 값 T_pass {t['T_pass']} s / {rep['rows']}행 = {t['s_row_raw']}) {c1} | "
            f"② 시도 {res['resources']['attempts']} RAM {ram} GiB VRAM {rep.get('vram_peak_gib')} {c2} | "
            f"③ 정직 {deep} probe qwen3.8-max AUC {a3} {res['auc_ci_' + deep]} {c3} (층별 {aucs}) | "
            f"(c) 대리 B + 18-class probe Δacc {fu['d']:+.4f} {fu['ci']} 고침 {fu['fixes']} 망침 {fu['breaks']} w {fu['ws']} | {verdict}")
    res['line'] = line
    print(json.dumps(res, ensure_ascii=False, indent=1)); print(line)
    json.dump(res, open(HERE / f'logs/{tag}judge_h7.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
