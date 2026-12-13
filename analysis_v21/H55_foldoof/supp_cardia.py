"""v21-H55 K3 post-result checks for fc_cardia_q8 (R55: reference only, verdict unchanged): grid edge, per-fold delta, shuffle controls,
within-prompt label-distinctness (group-structure use), agreement with A's mounted L24 / native-q8 bands.
    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H55_foldoof/supp_cardia.py > analysis_v21/H55_foldoof/logs/supp_cardia.log
"""
import io, contextlib, runpy, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(HERE / 'measure_pub_h55.py'))
B, Bq, Bql, nested, J, y, G, allr, np, wba, CAND, fold, tr = (ns[k] for k in ('B', 'Bq', 'Bql', 'nested', 'J', 'y', 'G', 'allr', 'np', 'wba', 'CAND', 'fold', 'tr'))
L = CAND['fc_cardia_q8']; rs = np.random.RandomState(57); out = {}
g4 = np.round(np.arange(0, 4.01, 0.2), 2)
C, w = nested(Bq, L, allr, g4); out['wide_grid_0_4'] = dict(w=w, **J.paired(y, Bq.argmax(1), C.argmax(1), G, rs))
for wf in (0.5, 1.0, 2.0):
    Cf = Bq + wf * L; out[f'fixed_w{wf}'] = J.paired(y, Bq.argmax(1), Cf.argmax(1), G, rs)
C, w = nested(Bq, L, allr)
out['per_B0_fold_delta'] = [round(wba(y[fold == f], C[fold == f].argmax(1)) - wba(y[fold == f], Bq[fold == f].argmax(1)), 4) for f in range(5)]
out['per_B0_fold_single'] = [round(wba(y[fold == f], L[fold == f].argmax(1)), 4) for f in range(5)]
sh = []
for s in range(5):
    p = np.random.RandomState(100 + s).permutation(len(y)); Cs, _ = nested(Bq, L[p], allr); sh.append(round(wba(y, Cs.argmax(1)) - wba(y, Bq.argmax(1)), 4))
out['row_shuffle_ctrl'] = sh
pid = tr.prompt_id.values
def distinct_rate(P):
    pr = P.argmax(1); r = [len(set(pr[pid == q])) == (pid == q).sum() for q in np.unique(pid)]; return round(float(np.mean(r)), 4)
out['prompts_all_labels_distinct'] = dict(truth=distinct_rate(np.eye(18)[y]), cardia=distinct_rate(L), Bq=distinct_rate(Bq), ut_lora=distinct_rate(CAND['ut_lora_v3_q8']))
pc = L.argmax(1); out['conf_q'] = np.percentile(np.exp(L.max(1)), [10, 50, 90]).round(3).tolist()
out['err_corr_vs_other_q8'] = {k: round(float(np.corrcoef((pc != y), (CAND[k].argmax(1) != y))[0, 1]), 4) for k in ('ut_lora_v3_q8', 'ar_model1_q8i', 'g4_qwen3_4b')}
C2, w2 = nested(Bql, L, allr); out['over_guard_lora24'] = dict(w=w2, **J.paired(y, Bql.argmax(1), C2.argmax(1), G, rs))
for k, v in out.items(): print(k, json.dumps(v))
json.dump(out, open(HERE / 'logs/supp_cardia.json', 'w'), indent=1)
