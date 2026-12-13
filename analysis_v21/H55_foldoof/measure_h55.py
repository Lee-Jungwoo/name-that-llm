"""v21-H55 (design.md, thresholds fixed before results): honest OOF of public LoRA24 fold adapters (mathleteutd q8v7 / glm9v3),
built from PC/Colab probe output (probe_l24.py) + fold identification (v20-H7 judge.py, unchanged), one nested share each
over B and over Bq = B + q38r4_oof (H34 / H44 frame, same code), plus the A-overlap guard Bq + lora24 OOF (H44).

    # after: analysis_v20/H7_v5fold/judge.py out/v21/H55/pc/<name>_lp.npz out/v21/H55/judge_<name>
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H55_foldoof/measure_h55.py q8v7 [glm9v3] > analysis_v21/H55_foldoof/logs/measure_h55.log
"""
import json, runpy, io, contextlib, sys, glob
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'analysis_v21/H44_mounted'))
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(ROOT / 'analysis_v21/H34_r3readers/measure_h34.py'))
B, M, nested, J, y, G, allr, np, wba, LABELS, tr = (ns[k] for k in ('B', 'M', 'nested', 'J', 'y', 'G', 'allr', 'np', 'wba', 'LABELS', 'tr'))
import cands_h44 as C  # noqa: E402
ids = tr.id.astype(str).values; N = len(y)
baB = wba(y, B.argmax(1)); assert abs(baB - 0.7109) <= 0.001, 'B reproduction off: stop'
Bq, wq = nested(B, M['q38r4_oof'], allr); baBq = wba(y, Bq.argmax(1)); assert abs(baBq - 0.7309) <= 0.001, 'Bq reproduction off: stop'
print('B', round(baB, 4), '| Bq', round(baBq, 4), wq)
L24 = C.stackfile(C.LV / 'notebook-inputs/notebook-inputs/ntl-lora24-fivefold-training/lora24_oof.npz', ids, LABELS, 'plain', 0)[0]
Bql, _ = nested(Bq, L24, allr)
srt = np.sort(B, 1); mg = srt[:, -1] - srt[:, -2]; low25 = mg <= np.quantile(mg, 0.25)
GEM = [LABELS.index(c) for c in LABELS if c.startswith('gemini')]; GLM = [LABELS.index(c) for c in LABELS if c.startswith('glm')]

def load(name):
    f = sorted(glob.glob(str(ROOT / f'out/v21/H55/judge_{name}/q8v5_oof_*.npz')))   # judge.py file name is fixed ('q8v5_'); content = <name>
    assert len(f) == 1, (name, f)
    z = np.load(f[0], allow_pickle=False)
    assert [str(x) for x in z['labels']] == list(LABELS) and (z['ids'].astype(str) == ids).all() and (z['y'] == y).all()
    L = z['logits'].astype(np.float64); assert np.isfinite(L).all(), 'OOF rows missing (time stop?): measure only full OOF'
    return J.lsm(L), str(f[0])

def ortho(base, cand):
    pb_, pc = base.argmax(1), cand.argmax(1); eb, ec = (pb_ != y).astype(float), (pc != y).astype(float)
    return dict(ba_single=round(wba(y, pc), 4), agree=round(float((pb_ == pc).mean()), 4), err_phi=round(float(np.corrcoef(eb, ec)[0, 1]), 4),
                base_wrong_cand_right=int(((eb == 1) & (ec == 0)).sum()), acc_on_base_wrong=round(float(1 - ec[eb == 1].mean()), 4))
def fam_ba(P, fam):
    s = np.isin(y, fam); return wba(y[s], np.array(fam)[P[s][:, fam].argmax(1)])

rs = np.random.RandomState(55)
res = dict(B=round(baB, 4), Bq=round(baBq, 4), Bq_w=wq, Bq_plus_lora24=round(wba(y, Bql.argmax(1)), 4))
CAND = {}
for name in sys.argv[1:]:
    CAND[name], res[f'{name}_file'] = load(name)
if len(CAND) == 2:
    CAND['pair_mean'] = J.lsm(sum(CAND.values()) / 2)
for k, L in CAND.items():
    r = ortho(Bq, L); r['leak'] = r['ba_single'] > 0.76
    r['fold_ba_B0'] = [round(wba(y[ns['fold'] == f], L[ns['fold'] == f].argmax(1)), 4) for f in range(5)]
    C1, w1 = nested(B, L, allr); r['over_B'] = dict(w=w1, **J.paired(y, B.argmax(1), C1.argmax(1), G, rs))
    C2, w2 = nested(Bq, L, allr); r['over_Bq'] = dict(w=w2, **J.paired(y, Bq.argmax(1), C2.argmax(1), G, rs))
    r['gem4_ba_delta_over_Bq'] = round(fam_ba(C2, GEM) - fam_ba(Bq, GEM), 4); r['glm2_ba_delta_over_Bq'] = round(fam_ba(C2, GLM) - fam_ba(Bq, GLM), 4)
    C3, w3 = nested(Bq, L * low25[:, None], allr); r['over_Bq_low25'] = dict(w=w3, **J.paired(y, Bq.argmax(1), C3.argmax(1), G, rs))
    C4, w4 = nested(Bql, L, allr); r['over_guard_lora24'] = dict(w=w4, **J.paired(y, Bql.argmax(1), C4.argmax(1), G, rs))
    o, g = r['over_Bq'], r['over_guard_lora24']
    # design.md 3장 (before results): PASS = over Bq delta >= 2SD and CI low > 0 and no leak and guard delta > 0; bundle = 0 < delta < 2SD; else FAIL
    if not r['leak'] and o['delta'] >= o['two_sd'] and o['ci95'][0] > 0 and g['delta'] > 0: v = 'PASS'
    elif o['delta'] > 0: v = 'BUNDLE'
    else: v = 'FAIL'
    r['verdict'] = v; res[k] = r; print(k, json.dumps(r))
print('\nverdicts', {k: res[k]['verdict'] for k in CAND})
json.dump(res, open(HERE / 'measure_h55.json', 'w'), indent=1)
