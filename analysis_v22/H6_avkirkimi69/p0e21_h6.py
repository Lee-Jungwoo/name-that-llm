"""v22-H6 덧붙임 P0-E2-1 (design 9장, ec670fe 결과 전): 정직 L69 18-class probe가 Kimi 아닌 행에서 18-way 정확도를 올리는가.

Rows: train with pooled L69 (H35 + H58 + v22-H5), B0 fold. Honest probe per fold: standardize -> PCA 18 -> multinomial LR C 0.1 (public
kprobe_d9_69_c01 form), centered logits. Base = proxy B OOF log-probs (v21-H34, BA 0.7109). Primary: Avkir's own rule (kimi_plan.candidates
-> kimi_plan.update, PROBE_WEIGHT 0.10). Threshold: non-Kimi rows Δacc >= +0.003 PASS, <= 0 FAIL.

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I -W ignore analysis_v22/H6_avkirkimi69/p0e21_h6.py | tee analysis_v22/H6_avkirkimi69/logs/p0e21_h6.log
"""
import contextlib, io, json, runpy, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H35_kimi')); sys.path.insert(0, str(ROOT / 'analysis_v21/H41_kirilltym/nbfiles'))
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(ROOT / 'analysis_v21/H34_r3readers/measure_h34.py'))
B, y, LABELS, tr, fold, wba = (ns[k] for k in ('B', 'y', 'LABELS', 'tr', 'fold', 'wba'))
import judge_h35 as J35  # noqa: E402
import kimi_plan as plan  # noqa: E402

LABELS = list(LABELS); KIM = LABELS.index('kimi-k3')
assert abs(wba(y, B.argmax(1)) - 0.7109) <= 0.001
ids = tr.id.astype(str).tolist()
Pz = None
for d in (ROOT / 'out/v21/H35/kernel_out_p0/h35', ROOT / 'out/v21/H58/kernel_out_kimi2/h58', ROOT / 'out/v22/H5/kernel_out_kimi3/h5k'):
    _, p = J35.read_kernel(d, ids)
    Pz = p if Pz is None else np.where(np.isfinite(p).all(1, keepdims=True), p, Pz)
rows = np.isfinite(Pz).all(1)
R = np.flatnonzero(rows); n = len(R)
print(f'rows with pooled L69: {n} (kimi {int((y[R] == KIM).sum())}), folds {np.bincount(fold[R], minlength=5).tolist()}')

# honest 18-class probe (fold-out logits, LABELS order)
probe = np.full((len(y), 18), np.nan)
for j in range(5):
    fit = rows & (fold != j); app = rows & (fold == j)
    sc = StandardScaler().fit(Pz[fit]); pc = PCA(18, random_state=0).fit(sc.transform(Pz[fit]))
    lr = LogisticRegression(C=0.1, max_iter=5000).fit(pc.transform(sc.transform(Pz[fit])), y[fit])
    z = np.full((app.sum(), 18), -30.0); z[:, lr.classes_] = lr.decision_function(pc.transform(sc.transform(Pz[app])))
    probe[app] = z - z.mean(1, keepdims=True)
yy, base, pr = y[R], B[R].astype(np.float64), probe[R]
nonk = yy != KIM
frame = pd.DataFrame({'id': tr.id.astype(str).values[R], 'text': tr.text.fillna('').astype(str).values[R]})
fam = np.array([c.split('-')[0] for c in LABELS])
cur = base.argmax(1); locked = fam[cur] == 'glm'
ref = np.full((n, 2), np.nan)
queue, _ = plan.candidates(base, LABELS, cur, locked, ref)
print(f'Avkir queue: {len(queue)} rows ({len(queue) / n:.3f}), locked {int(locked.sum())}')


def update(cap=True):
    sel = np.asarray(queue, dtype=np.int64)
    if cap:
        return plan.update(frame, LABELS, base, cur, locked, sel, pr[sel], np.zeros((len(sel), 18)), np.zeros(len(sel), bool))
    saved = plan.update.__globals__.get('PROBE_WEIGHT')
    src = plan.update  # uncapped copy: same loop, no cap
    out = cur.copy(); order = np.argsort(-base, axis=1, kind='stable'); delta = plan.PROBE_WEIGHT * pr[sel]
    for pos, i in enumerate(sel):
        a, b = order[i, :2]
        if locked[i] or a != cur[i] or LABELS[a].startswith('glm-'):
            continue
        valid = [jj for jj in (a, b) if jj == a or (not LABELS[jj].startswith('glm-') and plan.can_write(LABELS[jj], frame.text.iloc[i]))]
        out[i] = valid[int((base[i, valid] + delta[pos, valid]).argmax())]
    return out


def stats(new, mask, tag):
    a0 = (cur[mask] == yy[mask]); a1 = (new[mask] == yy[mask])
    d = a1.mean() - a0.mean(); fx = int((~a0 & a1).sum()); br = int((a0 & ~a1).sum())
    rs = np.random.RandomState(0); idx = np.flatnonzero(mask); dd = a1.astype(float) - a0.astype(float); full = dd[mask] if False else (new == yy).astype(float) - (cur == yy).astype(float)
    bs = [full[rs.choice(idx, len(idx))].mean() for _ in range(2000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f'  {tag}: n {int(mask.sum())} acc {a0.mean():.4f} -> {a1.mean():.4f} Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}] fixes {fx} breaks {br}')
    return dict(n=int(mask.sum()), acc0=round(float(a0.mean()), 4), acc1=round(float(a1.mean()), 4), d=round(float(d), 4), ci=[float(round(lo, 4)), float(round(hi, 4))], fixes=fx, breaks=br)


res = dict(rows=n, kimi=int((~nonk).sum()), queue=int(len(queue)))
try:
    new = update(True); res['capped'] = False
except ValueError as e:
    new = cur.copy(); res['capped'] = repr(e)[:120]
print('PRIMARY (Avkir rule, w 0.10, caps):', 'cap hit -> no change' if res['capped'] else f'changed {int((new != cur).sum())}')
res['primary_nonkimi'] = stats(new, nonk, 'non-Kimi'); res['primary_all'] = stats(new, np.ones(n, bool), 'all'); res['primary_kimi'] = stats(new, ~nonk, 'Kimi')
unc = update(False)
print('reference: no caps, changed', int((unc != cur).sum()), f'(cap would be {0.25 * len(queue):.0f} / {0.08 * n:.0f})')
res['nocap_nonkimi'] = stats(unc, nonk, 'non-Kimi (no caps)'); res['nocap_all'] = stats(unc, np.ones(n, bool), 'all (no caps)')
# (a) dense fusion, w chosen inside training folds
W = [0.05, 0.1, 0.2, 0.3, 0.5]; dense = cur.copy(); fr = fold[R]; ws = []
for j in range(5):
    t = fr != j; best = max(W, key=lambda w: ((base[t] + w * pr[t]).argmax(1) == yy[t]).mean()); ws.append(best)
    dense[fr == j] = (base[fr == j] + best * pr[fr == j]).argmax(1)
print('(a) dense fusion, nested w', ws)
res['dense_w'] = ws; res['dense_nonkimi'] = stats(dense, nonk, 'non-Kimi (dense)'); res['dense_all'] = stats(dense, np.ones(n, bool), 'all (dense)')
# (b) probe alone, 17 classes on non-Kimi rows
p17 = pr.copy(); p17[:, KIM] = -1e9
res['probe17_ba_nonkimi'] = round(float(wba(yy[nonk], p17[nonk].argmax(1))), 4); res['base_ba_nonkimi'] = round(float(wba(yy[nonk], base[nonk].argmax(1))), 4)
res['probe18_ba_all'] = round(float(wba(yy, pr.argmax(1))), 4)
print(f"(b) probe alone: 17-class BA on non-Kimi {res['probe17_ba_nonkimi']} (base {res['base_ba_nonkimi']}); 18-class BA all {res['probe18_ba_all']}")
d = res['primary_nonkimi']['d']
res['verdict'] = 'PASS' if d >= 0.003 else ('FAIL' if d <= 0 else 'mid')
res['line'] = (f"판정 입력(P0-E2-1): {n}행(kimi {res['kimi']}) 정직 L69 18-class probe(PCA 18 · LR C 0.1) · 대리 B 바탕 · Avkir 규칙(큐 {len(queue)}, w 0.10"
               f"{', 상한 걸림' if res['capped'] else ''}) Kimi 아닌 행 Δ {d:+.4f} {res['primary_nonkimi']['ci']} 고침 {res['primary_nonkimi']['fixes']} 망침 "
               f"{res['primary_nonkimi']['breaks']} → {res['verdict']} | 전체 Δ {res['primary_all']['d']:+.4f} {res['primary_all']['ci']} | 조밀 w{ws} Kimi 아닌 Δ "
               f"{res['dense_nonkimi']['d']:+.4f} | probe 단독 17-class BA {res['probe17_ba_nonkimi']}")
print(res['line'])
(ROOT / 'analysis_v22/H6_avkirkimi69/logs/p0e21_h6.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
