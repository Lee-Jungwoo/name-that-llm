"""v21-H44 R76 (before results): format, row order, label order and producer split vs B0 for each candidate OOF.
Prints NO balanced accuracy. Only: shapes, finiteness, row-sum checks, fold contingency with B0, prompt leakage across folds.

    OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H44_mounted/r76_h44.py > analysis_v21/H44_mounted/logs/r76_h44.log
"""
import json, sys, os
os.environ.setdefault('OMP_NUM_THREADS', '2')
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm')); sys.path.insert(0, str(ROOT / 'tools/eval'))
import judge_h20 as J  # noqa: E402
from ntl_eval import LABELS  # noqa: E402
import cands_h44 as C  # noqa: E402

tr, _, y, fold = J.load_base(); ids = tr.id.astype(str).values; G = tr.prompt_id.values; N = len(y)
res = {}


def split_check(name, f):
    if f is None:
        res[name]['split'] = 'unknown'; return
    cov = int((f >= 0).sum()); ct = np.zeros((5, 5), int)
    for a, b in zip(fold, f):
        if b >= 0: ct[a, b] += 1
    # prompt leak: a prompt whose rows sit in more than one producer fold => some val row's prompt was in that fold's training
    multi = sum(len(set(f[G == g])) > 1 for g in np.unique(G))
    same = bool(cov == N and all((ct[i] > 0).sum() == 1 for i in range(5)) and all((ct[:, j] > 0).sum() == 1 for j in range(5)))
    res[name].update(split=dict(rows_covered=cov, same_as_B0=same, prompts_split_across_folds=int(multi), contingency=ct.tolist()))


def fmt(name, L, **kw):
    res[name] = dict(shape=list(L.shape), finite=bool(np.isfinite(L).all()), expsum_max_err=round(float(np.abs(np.exp(L).sum(1) - 1).max()), 6), **kw)


for m in ('olmo13b_p4', 'olmo13b_p5', 'gemma9b_v1', 'glm9b_p4', 'q27b_p2x'):
    L, f, cfg = C.halley(m, LABELS, N); fmt(f'halley_{m}', L, base=cfg['base'], n_layers=cfg['n_layers'], max_len=cfg['max_len']); split_check(f'halley_{m}', f)
for h in ('plain', 'centered'):
    L, f = C.wemm(LABELS, N, h); fmt(f'wemm4_{h}', L); split_check(f'wemm4_{h}', f)
L, f = C.wemm(LABELS, N, 'plain', 'ntl-native-q8-multidepth-fivefold-0679'); fmt('nativeq8_plain(A has it)', L); split_check('nativeq8_plain(A has it)', f)
for enc in ('modernbert', 'deberta'):
    for ep in (1, 2):
        L = C.docenc(enc, ep, LABELS, y); fmt(f'doc_{enc}_e{ep}', L, note='trained on external rows only (stage-1) -> split-free'); res[f'doc_{enc}_e{ep}']['split'] = 'none (zero-shot on official)'
cf = C.cache_fold(ids)
for fn, key in (('ntl-oof-validation-cache/diverse_oof.npz', 'cache_diverse'), ('ntl-oof-validation-cache/finetuned_oof.npz', 'cache_finetuned'), ('ntl-oof-q35-heads/oof_predictions.npz', 'q35heads')):
    for s in range(3):
        L, kind = C.stackfile(C.ART / fn, ids, LABELS, 'nested', s); fmt(f'{key}_nested_s{s}', L, kind=kind); split_check(f'{key}_nested_s{s}', cf)
z = np.load(C.LV / 'notebook-inputs/notebook-inputs/ntl-lora24-fivefold-training/lora24_oof.npz', allow_pickle=False)
assert (z['ids'].astype(str) == ids).all() and (np.array([str(s) for s in z['labels']])[z['y']] == tr.model.values).all()
res['lora24_groups_vs_prompt'] = bool((z['groups'].astype(str) == np.array([str(p) for p in G])).all()) if z['groups'].dtype.kind == 'U' else 'n/a'
L, kind = C.stackfile(C.LV / 'notebook-inputs/notebook-inputs/ntl-lora24-fivefold-training/lora24_oof.npz', ids, LABELS, 'plain', 0); fmt('lora24_plain_s0', L, kind=kind)
z = np.load(C.LV / 'notebook-inputs/notebook-inputs/ntl-remote-tail-oof/large_context_stress_oof.npz', allow_pickle=False)
assert (z['ids'].astype(str) == ids).all(); lab = [str(s) for s in z['labels']]
L = C.to_lp(z['plain'], lab, LABELS, 'prob' if z['plain'].min() >= 0 else 'logit'); fmt('tail_stress_plain', L)
for k, v in res.items():
    print(k, json.dumps(v))
json.dump(res, open(HERE / 'r76_h44.json', 'w'), indent=1)
