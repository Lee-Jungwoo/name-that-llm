"""v21-H63 candidate loaders (design de44d9a). Same contract as v21-H62 cands_h62.load_all:
name -> dict(lp (N,18) log-prob in train.csv row order / LABELS columns, cols None, kind, src, lab_src, fold (producer fold, -1 unknown), rows bool).
No downloaded code is run; npz read with allow_pickle=False (object arrays via H62 restricted unpickler).
Feature tables (R1D-02 chatc, R1D-13 lik/fingerprints) -> our own B0 5-fold OOF head (StandardScaler + LR, C by inner GroupKFold(3)).
"""
import json, sys, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H62_honestoof'))
import cands_h62 as C62  # noqa: E402  (safe_npz, lsm, to_lp, by_id, ALPHA)
lsm, to_lp, by_id, safe_npz, ALPHA = C62.lsm, C62.to_lp, C62.by_id, C62.safe_npz, C62.ALPHA
DL = ROOT / 'out/v21/H63/dl'; KG = DL / 'kg'; SID = ROOT / 'out/v21/H29/ext/sidd'


def lr_oof(X, y, fold, G, wba, Cs=(0.03, 0.1, 0.3, 1.0)):
    """our B0 outer-5-fold OOF head on public label-free features; C picked by inner GroupKFold(3) BA; NaN -> train median."""
    X = np.asarray(X, dtype=np.float64); N = len(y); out = np.zeros((N, 18)); picked = []

    def fp(tr, te, C):
        med = np.nanmedian(X[tr], 0); med = np.where(np.isfinite(med), med, 0.0)
        A = np.where(np.isfinite(X[tr]), X[tr], med); B = np.where(np.isfinite(X[te]), X[te], med)
        sc = StandardScaler().fit(A); m = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(A), y[tr])
        P = np.full((len(te), 18), -50.0); P[:, m.classes_] = m.predict_log_proba(sc.transform(B)); return lsm(P)
    for k in range(5):
        trk = np.flatnonzero(fold != k); te = np.flatnonzero(fold == k); best = None
        for C in Cs:
            inner = np.zeros((len(trk), 18))
            for a, b in GroupKFold(3).split(trk, groups=G[trk]):
                inner[b] = fp(trk[a], trk[b], C)
            s = wba(y[trk], inner.argmax(1)); best = max(best or (s, C), (s, C))
        picked.append(best[1]); out[te] = fp(trk, te, best[1])
    return out, picked


def load_all(LABELS, ids, y_names, y, fold, G, wba):
    N = len(ids); C = {}; allr = np.ones(N, bool); pos = {s: i for i, s in enumerate(ids)}

    def put(name, lp, cols, kind, src, lab_src, fo=None, rows=None, **kw):
        C[name] = dict(lp=lp, cols=cols, kind=kind, src=src, lab_src=lab_src, fold=np.full(N, -1) if fo is None else fo, rows=allr if rows is None else rows, **kw)

    # R1D-01 navigator63 Run6A 27B NF4 fold0 540 rows (kernel output, logits named columns)
    p = pd.read_parquet(DL / 'nv/qwen38_fold0_logits.parquet'); r = by_id(p.id.astype(str), ids)
    assert (p.truth.values == np.asarray(y_names)[r]).all(), 'nv truth != train labels'
    X = np.zeros((N, 18)); X[r] = p[LABELS].values; rows = np.zeros(N, bool); rows[r] = True; fo = np.full(N, -1); fo[r] = 0
    lp, cols, kind = to_lp(X, LABELS, LABELS, 'logit'); lp[~rows] = 0.0
    put('nv_run6a_f0', lp, cols, kind, 'Kaggle kernel navigator63/ntl-qwen38-27b-fold0-oof qwen38_fold0_logits.parquet', 'parquet named columns; truth == train (checked)', fo, rows)

    # R1D-02 siddhantrajhans chatc PB115 feature table -> our LR head
    t = pd.read_parquet(SID / 'pb_train_chatc.parquet'); r = by_id(t.id.astype(str), ids); F = np.zeros((N, t.shape[1] - 1)); F[r] = t.drop(columns='id').values
    oof, cs = lr_oof(F, y, fold, G, wba)
    put('sd_chatc_lr', oof, None, 'logit', f'local siddhantrajhans pb_train_chatc.parquet ({F.shape[1]} cols) -> our B0 LR head C={cs}', 'our head (LABELS)', fold.copy())

    # R1D-03 amanatar PB115 L160 max diverse heads (y / groups in file; label order alphabetical = H5 loader)
    z = safe_npz(ROOT / 'out/v21/H5/dl/pb115_L160_max_diverse_oofs.npz')
    assert (np.array(ALPHA)[z['y'].astype(int)] == np.asarray(y_names)).all(), 'pb115 diverse y != train (alphabetical)'
    gz = np.asarray(z['groups']).astype(str)
    for k in ('mt_lr', 'mt_lgb', 'eng_lr', 'eng_lgb1', 'eng_lgb2', 'eng_et', 'eng_mlp', 'eng_xgb', 'eng_cat'):
        put(f'am_d_{k}', *to_lp(z[k], ALPHA, LABELS), f'Kaggle amanatar/ntl-pb115-depth512-and-multifamily-oof-bank pb115_L160_max_diverse_oofs.npz {k}', 'y int == alphabetical index (checked)', groups_file=gz)

    # R1D-04 amanatar depth (low reasoning L160..L512) OOFs (ids, labels in file)
    z = safe_npz(KG / 'amanatar__ntl-pb115-depth512-and-multifamily-oof-bank/pb115_depth_and_ensemble_oofs.npz'); r = by_id(np.asarray(z['ids']).astype(str), ids)
    lab = [str(s) for s in z['labels']]
    for k in z:
        a = np.asarray(z[k])
        if a.ndim == 2 and a.shape == (N, 18):
            X = np.zeros((N, 18)); X[r] = a
            put(f'am_depth_{k}', *to_lp(X, lab, LABELS), f'Kaggle amanatar/... pb115_depth_and_ensemble_oofs.npz {k}', 'npz labels; ids')

    # R1D-05 siddhantrajhans q14_seth (Cq only; H34 measured over B)
    z = np.load(SID / 'oof__q14_seth__stage1_on_train.npz', allow_pickle=False); r = by_id(np.asarray(z['ids']).astype(str), ids); X = np.zeros((N, 18)); X[r] = z['lp']
    put('sd_q14_seth', *to_lp(X, [str(s) for s in z['labels']], LABELS, 'logit'), 'local siddhantrajhans oof__q14_seth__stage1_on_train.npz lp', 'npz labels; ids')

    # R1D-06 aikhmelnytskyy merged-part-01 cl1 TPU: MiniCPM5-2B, Gemma-3-1B (ensemble_oof arrays; job_f* assembly cross-check)
    E = KG / 'aikhmelnytskyy__name-that-llm-merged-part-01/ntl_cl1_tpu'; z = np.load(E / 'ensemble_oof.npz', allow_pickle=False)
    assert (np.array(ALPHA)[z['y']] == np.asarray(y_names)).all(), 'cl1 y != train (alphabetical)'
    for m in ('minicpm5_2b_base', 'gemma3_1b'):
        info = json.loads((E / m / 'cl1_info.json').read_text()); lab = info['classes']
        J = np.zeros((N, 18)); seen = np.zeros(N, bool)
        for k in range(5):
            j = np.load(E / m / f'job_f{k}.npz', allow_pickle=False); J[j['ev']] = j['G'][int(j['best_ckpt']) - 1]; seen[j['ev']] = True  # best_ckpt 1-based (cl1_info f0_ckpt6 = G[5])
        A = z[m]; agree = float((A.argmax(1) == J.argmax(1)).mean())
        put(f'ak_{m}', *to_lp(A, lab, LABELS), f'Kaggle aikhmelnytskyy/name-that-llm-merged-part-01 ntl_cl1_tpu/ensemble_oof.npz {m}', f'cl1_info classes; job_f* best_ckpt assembly argmax agreement {agree:.3f}, rows seen {int(seen.sum())}', z['fold'].astype(int))

    # R1D-09 andreshzapke CSVs (id, text_sha256, p_<label>)
    for nm, f in (('az_qwen4b', 'andreshzapke__qwen-validation-probs-5k/qwen_validation_probabilities.csv'),
                  ('az_stylo_cbm', 'andreshzapke__stylometry/stylometry/validation_probabilities.csv'),
                  ('az_tfidf_word', 'andreshzapke__tdf-idf/tfidf/word_validation_probabilities.csv'),
                  ('az_tfidf_char', 'andreshzapke__tdf-idf/tfidf/char_validation_probabilities.csv'),
                  ('az_tfidf_comb', 'andreshzapke__tdf-idf/tfidf/combined_validation_probabilities.csv')):
        d = pd.read_csv(KG / f); r = by_id(d.id.astype(str), ids); X = np.zeros((N, 18)); X[r] = d[[f'p_{l}' for l in LABELS]].values
        assert (d.true_model.values == np.asarray(y_names)[r]).all()
        put(nm, *to_lp(X, LABELS, LABELS), f'Kaggle {f.split("/")[0].replace("__", "/")} {f.split("/", 1)[1]}', 'csv named columns; true_model == train (checked)', text_sha=dict(zip(d.id.astype(str), d.text_sha256)))

    # R1D-10 kirito1sasa exp005 Qwen3-8B LoRA
    d = pd.read_parquet(KG / 'kirito1sasa__ntl-exp005-oof/oof_preds.parquet'); r = by_id(d.id.astype(str), ids); X = np.zeros((N, 18)); X[r] = d[[f'prob_{l}' for l in LABELS]].values
    fo = np.full(N, -1); fo[r] = d.fold.values.astype(int)
    put('kr_exp005_q8', *to_lp(X, LABELS, LABELS), 'Kaggle kirito1sasa/ntl-exp005-oof oof_preds.parquet', 'parquet named prob_ columns', fo, target_ok=bool((d.target.astype(str).values == np.asarray(y_names)[r]).all()) if d.target.dtype.kind in 'OU' else None)

    # R1D-13 msamarth2882 multi-LM likelihood / fingerprint features -> our LR head (no prompt centering)
    M = KG / 'msamarth2882__ntl-set-1001/kaggle_upload/features'; blocks = {}
    for b in ('lik_glm4_9b', 'lik_gemma3_1b', 'lik_smollm2_360m', 'lik_qwen3_8b', 'fingerprints'):
        t = pd.read_parquet(M / f'{b}.parquet'); r = by_id(t.index.astype(str), ids); F = np.full((N, t.shape[1]), np.nan); F[r] = t.select_dtypes('number').values if t.select_dtypes('number').shape[1] == t.shape[1] else t.apply(pd.to_numeric, errors='coerce').values
        blocks[b] = F
    for b in ('lik_glm4_9b', 'lik_gemma3_1b', 'lik_smollm2_360m', 'lik_qwen3_8b'):
        oof, cs = lr_oof(blocks[b], y, fold, G, wba); put(f'ms_{b}', oof, None, 'logit', f'Kaggle msamarth2882/ntl-set-1001 {b}.parquet -> our B0 LR head C={cs}', 'our head', fold.copy())
    F = np.hstack([blocks[b] for b in ('lik_glm4_9b', 'lik_gemma3_1b', 'lik_smollm2_360m', 'lik_qwen3_8b')])
    oof, cs = lr_oof(F, y, fold, G, wba); put('ms_lik_all4', oof, None, 'logit', f'msamarth2882 4 lik blocks -> our B0 LR head C={cs}', 'our head', fold.copy())
    oof, cs = lr_oof(blocks['fingerprints'], y, fold, G, wba); put('ms_fp', oof, None, 'logit', f'msamarth2882 fingerprints.parquet -> our B0 LR head C={cs}', 'our head', fold.copy())
    return C
