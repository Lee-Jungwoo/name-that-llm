"""v21-H44 candidate loaders: every public OOF is returned as (2699, 18) log-probabilities in train.csv row order and
ntl_eval.LABELS column order, plus an optional fold map of the producer's own split (None when unknown).

No downloaded code is run; npz are read with allow_pickle=False.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LV = ROOT / 'out/v21/H44/dl/lv'
HA = ROOT / 'out/v21/H44/dl/halley'
ART = LV / 'name-that-llm-artifacts'


def lsm(x):
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def to_lp(X, lab, LABELS, kind):
    X = np.asarray(X, dtype=np.float64)[:, [list(lab).index(l) for l in LABELS]]
    if kind == 'prob':
        return np.log(np.clip(X / X.sum(1, keepdims=True), 1e-6, 1))
    return lsm(X)


def halley(m, LABELS, N):
    D = HA / m
    meta = next(json.loads((D / f).read_text()) for f in ('full_meta.json', 'fold0_meta.json') if (D / f).exists())
    X = np.load(D / 'oof_logp.npy', allow_pickle=False); assert X.shape == (N, 18), X.shape
    fold = np.full(N, -1)
    for k in range(5):
        fold[np.load(D / f'fold{k}_val_idx.npy', allow_pickle=False)] = k
    return to_lp(X, meta['labels'], LABELS, 'logit'), fold, meta['cfg']


def wemm(LABELS, N, head='plain', which='ntl-native-wemm4-fivefold-0679'):
    D = LV / which
    lab = json.loads((D / 'manifest.json').read_text())['classes']
    z = np.load(D / 'oof_reference.npz', allow_pickle=False); X = z[head]; assert X.shape == (N, 18)
    fold = np.full(N, -1)
    for k in range(5):
        sp = json.loads((D / f'fold{k}/split.json').read_text())
        vk = [k2 for k2 in sp if k2 != 'training_rows' and isinstance(sp[k2], list)]
        val = sp[vk[0]] if vk else sorted(set(range(N)) - set(sp['training_rows']))
        fold[np.asarray(val, int)] = k
    return to_lp(X, lab, LABELS, 'logit'), fold


def docenc(enc, ep, LABELS, y):
    z = np.load(LV / f'document-{enc}-07nov/document-{enc}-07nov/external-epoch{ep}-official.npz', allow_pickle=False)
    lab = [str(s) for s in z['labels']]
    assert (np.array(lab)[z['y']] == np.array(LABELS)[y]).all(), f'{enc} row order != train.csv'
    return to_lp(z['logits'], lab, LABELS, 'logit')


def stackfile(path, ids, LABELS, arr='nested', scen=0, comp=None):
    z = np.load(path, allow_pickle=False)
    assert (z['ids'].astype(str) == ids).all(), f'{path.name} ids != train.csv order'
    lab = [str(s) for s in (z['labels'] if 'labels' in z.files else z['classes'])]
    if comp is None:
        X = z[arr][scen]
    else:
        X = z['components'][[str(c) for c in z['component_names']].index(comp), scen]
    kind = 'prob' if X.min() >= 0 and np.allclose(X.sum(1), 1, atol=1e-3) else 'logit'
    return to_lp(X, lab, LABELS, kind), kind


def cache_fold(ids):
    pos = {s: i for i, s in enumerate(ids)}; fold = np.full(len(ids), -1)
    for k in range(5):
        z = np.load(ART / f'ntl-oof-validation-cache/q35__outer{k}.npz', allow_pickle=False)
        fold[[pos[s] for s in z['ids'].astype(str)]] = k
    return fold
