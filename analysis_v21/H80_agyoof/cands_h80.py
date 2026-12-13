"""v21-H80 candidate loaders (agy R2 R2E-01..14 + agy R1 R1E-01..16, deduplicated). Same contract as v21-H62/H63 load_all:
name -> dict(lp (N,18) log-prob in train.csv row order / LABELS columns, cols None|family idx, kind, src, lab_src, fold (producer fold, -1 unknown), rows bool, card).
No downloaded code is run; npz via H62 safe_npz (restricted unpickler), safetensors not opened, joblib/pt/pickle not opened.
Feature tables -> our own B0 5-fold OOF head (H63 lr_oof: StandardScaler + LR, C by inner GroupKFold(3)); label columns dropped.
"""
import sys, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v21/H62_honestoof')); sys.path.insert(0, str(ROOT / 'analysis_v21/H63_honestoof2'))
import cands_h62 as C62  # noqa: E402
import cands_h63 as C63  # noqa: E402
lsm, to_lp, by_id, safe_npz, ALPHA, lr_oof = C62.lsm, C62.to_lp, C62.by_id, C62.safe_npz, C62.ALPHA, C63.lr_oof
DL = ROOT / 'out/v21/H80/dl'; KG = DL / 'kg'; GH = DL / 'gh'
LAYER = 24          # frozen-layer probe index for abh001 Qwen3-4B/8B (fixed before results; 37-entry stacks, entry 0 = token embeddings)
DROP = {'id', 'prompt_id', 'model', 'family', 'model_family', 'label', 'y', 'lab', 'label_idx', 'fold'}


def load_all(LABELS, ids, y_names, y, fold, G, wba, heads=True):
    N = len(ids); C = {}; allr = np.ones(N, bool); y_names = np.asarray(y_names)

    def put(name, card, lp, cols, kind, src, lab_src, fo=None, rows=None, **kw):
        C[name] = dict(card=card, lp=lp, cols=cols, kind=kind, src=src, lab_src=lab_src, fold=np.full(N, -1) if fo is None else np.asarray(fo),
                       rows=allr if rows is None else rows, **kw)

    def head(name, card, F, src):
        if not heads:
            return
        oof, cs = lr_oof(F, y, fold, G, wba)
        put(name, card, oof, None, 'logit', f'{src} ({F.shape[1]} cols) -> our B0 LR head C={cs}', 'our head (LABELS)', fold.copy())

    def feat_table(t, idcol='id'):
        r = by_id(t[idcol].astype(str), ids); keep = [c for c in t.columns if c not in DROP and pd.api.types.is_numeric_dtype(t[c])]
        F = np.full((N, len(keep)), np.nan); F[r] = t[keep].to_numpy(dtype=np.float64); return F, keep

    # ---------- richardyliu/Name-That-LLM (GitHub, no LICENSE; diagnostic) — row order = data/processed/folds.parquet ----------
    fp = pd.read_parquet(GH / 'data/processed/folds.parquet'); assert (fp.id.astype(str).values == ids).all()
    lm = pd.read_csv(GH / 'data/processed/label_map.csv'); rl_lab = list(lm.sort_values('label_idx').model)
    assert (np.array(rl_lab)[fp.label_idx.values] == y_names).all(); rl_fold = fp.fold.values
    for nm, f, card in [('rl_gemma2_9b_v5', 'gemma2_9b_v5_s2', 'R2E-03/R1E-10'), ('rl_glm4_9b_v5', 'glm4_9b_v5_s2', 'R2E-03/R1E-10'),
                        ('rl_qemb8b_v5', 'qwen3_emb_8b_v5_s2', 'R2E-07/R1E-10'), ('rl_q14b_v5', 'qwen3_14b_v5_s2', 'R2E-07/R1E-10'),
                        ('rl_mf_crel_lgb', 'multifamily_crel_logprob_stylo_lgb', 'R2E-07/R1E-06'), ('rl_mf_joint_probe', 'multifamily_joint_probe', 'R2E-07'),
                        ('rl_q4b_lp_lgb', 'qwen3_4b_base_logprob_only_lgb', 'R2E-07'), ('rl_q4b_ml_raw', 'qwen3_4b_base_multilayer_raw', 'R2E-07'),
                        ('rl_deberta_l', 'deberta_v3_large', 'R2E-07/R1E-10'), ('rl_track1', 'track1_blend', 'R2E-09'),
                        ('rl_stylo_lgb', 'stylo_lgb', 'R2E-09'), ('rl_stylo_lr', 'stylo_lr', 'R2E-09'), ('rl_stylo_svc', 'stylo_svc', 'R2E-09')]:
        X = np.load(GH / f'outputs/oof/{f}_logits.npy', allow_pickle=False)
        put(nm, card, *to_lp(X, rl_lab, LABELS, 'logit'), f'GitHub richardyliu/Name-That-LLM outputs/oof/{f}_logits.npy', 'label_map.csv; row order folds.parquet (== train id)', rl_fold)
    put('rl_qemb8b_v4', 'R2E-07(ref)', *to_lp(np.load(GH / 'outputs/oof/qwen3_emb_8b_v4_s2_logits.npy'), rl_lab, LABELS, 'logit'), 'richardyliu v4 emb (ref)', 'label_map.csv', rl_fold)
    # ref-NLL feature tables (R2E-01 / R1E-06): per family 24 cols, all4 96, all4x 96 + 36 cross-family deltas (train_meta_stacker.py formula, re-written)
    fams = ['gemma2', 'glm4', 'llama31', 'qwen14b']; Fr = {}
    for fa in fams:
        t = pd.read_parquet(GH / f'outputs/features/ref_{fa}_train.parquet'); Fr[fa], cols = feat_table(t); Fr[fa + '_cols'] = cols
        head(f'rl_ref_{fa}', 'R2E-01/R1E-06', Fr[fa], f'richardyliu ref_{fa}_train.parquet')
    A4 = np.hstack([Fr[f] for f in fams]); head('rl_ref_all4', 'R2E-01/R1E-06', A4, 'richardyliu ref_* all4')
    dl = []
    for i in range(4):
        for j in range(i + 1, 4):
            for st in ('lp_mean', 'lp_q50', 'bpc', 'fdg', 'ent_mean', 'top1'):
                a, b = f'ref_{fams[i]}:{st}', f'ref_{fams[j]}:{st}'
                ci, cj = Fr[fams[i] + '_cols'], Fr[fams[j] + '_cols']
                if a in ci and b in cj:
                    dl.append(Fr[fams[i]][:, ci.index(a)] - Fr[fams[j]][:, cj.index(b)])
    head('rl_ref_all4x', 'R2E-01/R1E-06', np.hstack([A4, np.stack(dl, 1)]), f'richardyliu ref_* all4 + {len(dl)} cross-family deltas')
    st = pd.read_parquet(GH / 'data/processed/train_stylo_features.parquet'); assert len(st) == N
    head('rl_stylo323', 'R2E-09', st.select_dtypes('number').to_numpy(dtype=np.float64), 'richardyliu train_stylo_features.parquet (folds.parquet row order)')

    # ---------- R2E-02 / R1E-01 ayhampar frozen Gemma-4-12B deep (alphabetical classes per meta.json; row order = train) ----------
    D = KG / 'ayhampar__ntl-frozen-gemma4-12b-deep'
    put('ay_g4deep', 'R2E-02/R1E-01', *to_lp(np.load(D / 'oof_best.npy').astype(np.float64), ALPHA, LABELS), 'Kaggle ayhampar/ntl-frozen-gemma4-12b-deep oof_best.npy', 'meta.json classes (alphabetical); row order train (G0 acc)')
    put('ay_g4deep_ref', 'R2E-02(ref)', *to_lp(np.load(D / 'ref_bf16_logprobs.npy').astype(np.float64), ALPHA, LABELS), 'ayhampar ref_bf16_logprobs.npy (ref)', 'alphabetical')

    # ---------- R2E-06 / R1E-05 prvsiyan two-stage Qwen3-8B L24 (2429 unsealed rows; named columns in csv) ----------
    p = pd.read_csv(KG / 'prvsiyan__ntl-qwen3-8b-lora24-two-stage-adapters/oof_predictions.csv'); assert (p.id.astype(str).values == ids).all() and (p.model.values == y_names).all()
    sa = np.load(KG / 'prvsiyan__ntl-qwen3-8b-lora24-two-stage-adapters/oof/oof_probs__seedavg.npy'); rows = np.isfinite(sa).all(1)
    pc = [c for c in p.columns if c.startswith('p_')]; Xc = p[pc].to_numpy(dtype=np.float64)
    X = np.where(rows[:, None], sa, 1.0 / 18); lp, cols, kind = to_lp(X, ALPHA, LABELS, 'prob'); lp[~rows] = 0.0
    put('pv_q8l24_seedavg', 'R2E-06/R1E-05', lp, cols, kind, 'Kaggle prvsiyan/... oof/oof_probs__seedavg.npy (2429 unsealed rows)', 'alphabetical (checked vs csv p_* in fmt)', p.fold.values, rows,
        csv_argmax_agree=float((Xc[rows].argmax(1) == np.nan_to_num(sa[rows]).argmax(1)).mean()), csv_cols=pc[:3])

    # ---------- R2E-08 / R1E-13 abh001 frozen LM features + maeli-c StyleDistance / mpnet ----------
    D = KG / 'abh001__ntl-frozen-lm-features-train'; ix = pd.read_csv(D / 'index.csv'); assert (ix.id.astype(str).values == ids).all()
    head('abh_eg2', 'R2E-08/R1E-13', np.load(D / 'embeddinggemma2_document.npy').astype(np.float64), 'abh001 embeddinggemma2_document.npy')
    head('abh_loglik', 'R2E-08/R1E-13', np.hstack([np.load(D / f'qwen3_{m}_base_loglik.npy') for m in ('1p7b', '4b')]).astype(np.float64), 'abh001 qwen3_{1p7b,4b}_base_loglik.npy')
    for m in ('4b', '8b'):
        f = D / f'qwen3_{m}_base_layers.npy'
        if f.exists():
            Lr = np.load(f, mmap_mode='r', allow_pickle=False); head(f'abh_q{m}_L{LAYER}', 'R2E-08/R1E-13', np.asarray(Lr[:, LAYER, :], dtype=np.float64), f'abh001 qwen3_{m}_base_layers.npy[:, {LAYER}]')
    Dm = DL / 'gh_maeli'; tm = pd.read_csv(Dm / 'kaggle_dataset/train.csv'); assert (tm.id.astype(str).values == ids).all()
    for m in ('styledistance', 'mpnet'):
        head(f'mc_{m}', 'R1E-13', np.load(Dm / f'embedded_train_dataset/{m}_embeddings.npy').astype(np.float64), f'GitHub maeli-c/name-that-llm {m}_embeddings.npy (MIT)')

    # ---------- R2E-10 / R1E-15 suyuchuan kernel output (row order = oof_predictions.parquet == train; alphabetical cols) ----------
    D = KG / 'k__suyuchuan__name-that-llm-cpu-baseline-fold-honest-encoder'; so = pd.read_parquet(D / 'oof_predictions.parquet'); assert (so.id.astype(str).values == ids).all()
    for nm, f in (('su_encoder', 'encoder_oof_logits'), ('su_sparse', 'sparse_oof_scores')):
        put(nm, 'R2E-10/R1E-15', *to_lp(np.load(D / f'{f}.npy').astype(np.float64), ALPHA, LABELS, 'logit'), f'Kaggle kernel suyuchuan/... {f}.npy', 'alphabetical (G0 acc; encoder_pred col cross-check in fmt)', so.fold.values,
            pred_col=so['encoder_pred' if nm == 'su_encoder' else 'sparse_pred'].values)

    # ---------- R2E-11 zbigniewkirchner instyle fold0 539 rows: plain readout = features @ coef.T + b (center_* excluded) ----------
    D = KG / 'zbigniewkirchner__ntl-qwen3-8b-lora-instyle/fold0'; zf = safe_npz(D / 'validation_features.npz'); ro = safe_npz(D / 'readouts.npz')
    r = by_id(zf['ids'].astype(str), ids); Fz = zf['features'].astype(np.float64); rows = np.zeros(N, bool); rows[r] = True; fo = np.full(N, -1); fo[r] = 0
    X = np.zeros((N, 18)); X[r] = Fz @ ro['plain_coef'].T.astype(np.float64) + ro['plain_intercept']
    lp, cols, kind = to_lp(X, [str(s) for s in ro['classes']], LABELS, 'logit'); lp[~rows] = 0.0
    put('zk_instyle_plain', 'R2E-11', lp, cols, kind, 'Kaggle zbigniewkirchner/ntl-qwen3-8b-lora-instyle fold0 validation_features @ plain_coef', 'readouts classes', fo, rows)
    X = np.zeros((N, 5)); X[r] = Fz @ ro['claude_coef'].T.astype(np.float64) + ro['claude_intercept']
    lp, cols, kind = to_lp(X, [str(s) for s in ro['claude_classes']], LABELS, 'logit'); lp[~rows] = 0.0
    put('zk_claude5', 'R2E-11', lp, cols, kind, 'zbigniewkirchner fold0 claude_coef (5-way family reader)', 'claude_classes', fo, rows)

    # ---------- R2E-14 multi-author stylometry tables -> our heads; dariushafshar hard OOF ----------
    D = KG / 'dariushafshar__name-that-llm-style-fingerprints'
    head('dh_style', 'R2E-14', feat_table(pd.read_csv(D / 'style_features.csv'))[0], 'dariushafshar style_features.csv')
    o = pd.read_csv(D / 'oof_predictions.csv'); r = by_id(o.id.astype(str), ids); X = np.full((N, 18), 0.1 / 17)
    X[r, [LABELS.index(s) for s in o.oof_pred]] = 0.9
    put('dh_oofpred', 'R2E-14', *to_lp(X, LABELS, LABELS, 'prob'), 'dariushafshar oof_predictions.csv (hard pred -> 0.9 one-hot)', 'string labels')
    head('wm_stylo', 'R2E-14', feat_table(pd.read_csv(KG / 'wenimohamed__name-that-llm-stylometry-features-v1/train_stylometry_features.csv'))[0], 'wenimohamed train_stylometry_features.csv')
    head('ra_stylo', 'R2E-14', feat_table(pd.read_csv(KG / 'ramprasadatluri__name-that-llm-stylometry-features/stylometry_features_train.csv'))[0], 'ramprasadatluri stylometry_features_train.csv')
    head('pd_stylo', 'R2E-14', feat_table(pd.read_parquet(KG / 'pablodiegoo__name-that-llm-stylometric-family-audit-priors/ntl_train_stylometric_features.parquet'))[0], 'pablodiegoo ntl_train_stylometric_features.parquet')

    # ---------- R1E-02 / 03 / 04 arbaazk bundles (plain only; cent/gauss excluded) ----------
    for nm, card, f, key in (('ab_q14v2', 'R1E-02', 'k__arbaazk__name-that-llm-q14-two-stage-qlora-v2/out_q14/oof_q14_v2_bundle.npz', 'lp_q14_plain'),
                             ('ab_q8emb', 'R1E-03', 'k__arbaazk__name-that-llm-qwen3-embed-8b-trainer/out_q8emb/oof_qwen_embed_bundle.npz', 'lp_q8emb_plain'),
                             ('ab_mbert', 'R1E-04', 'k__arbaazk__name-that-llm-apex-champion-trainer/out/oof_bundle.npz', 'lp_mbert'),
                             ('ab_qwen8', 'R1E-04', 'k__arbaazk__name-that-llm-apex-champion-trainer/out/oof_bundle.npz', 'lp_qwen_plain')):
        z = safe_npz(KG / f); r = by_id(z['ids'].astype(str), ids); lab = [str(s) for s in z['labels']]
        assert (np.array(lab)[z['y']] == y_names[r]).all()
        X = np.zeros((N, 18)); X[r] = z[key]; fo = np.full(N, -1)
        if 'folds' in z: fo[r] = z['folds']
        pf = np.empty(N, dtype=object); pf[r] = np.asarray(z['prompts']).astype(str)
        put(nm, card, *to_lp(X, lab, LABELS, 'logit'), f'Kaggle kernel arbaazk {f.split("/")[0][3:]} {key}', 'npz labels; y == train (checked)', fo, prompts_file=pf.astype(str))
    # R1E-08 arbaazk ll8 per-fold valid_oof (idx = train row index; labels alphabetical as in sibling bundles)
    X = np.zeros((N, 18)); fo = np.full(N, -1)
    for k in range(5):
        z = safe_npz(KG / f'k__arbaazk__name-that-llm-apex-v4-mb-llama-trainer/out_v4/ll8_2s_f{k}/valid_oof.npz'); X[z['idx']] = z['logits_plain']; fo[z['idx']] = k
    assert (fo >= 0).all()
    put('ab_ll8', 'R1E-08', *to_lp(X, ALPHA, LABELS, 'logit'), 'Kaggle kernel arbaazk/name-that-llm-apex-v4-mb-llama-trainer ll8_2s_f*/valid_oof.npz logits_plain', 'alphabetical (G0 acc); idx = train row', fo)

    # ---------- R1E-07 andreshzapke zero-train-row E6 logistic (row order via text sha256) ----------
    z = safe_npz(KG / 'k__andreshzapke__classify-train-on-extended-features/global_e6_logistic_warm_residual_gpu/official_predictions.npz')
    sha = np.array([hashlib.sha256(t.encode('utf-8')).hexdigest() for t in TEXTS])
    r = by_id(z['val_text_hashes'].astype(str), sha); lab = [str(s) for s in z['labels']]; assert (np.array(lab)[z['y_val']] == y_names[r]).all()
    for nm, key in (('az_e6_warm', 'E6_Logistic_warm__scores'), ('az_e6_resid', 'E6_Logistic_residual__scores')):
        X = np.zeros((N, 18)); X[r] = z[key]
        put(nm, 'R1E-07', *to_lp(X, lab, LABELS, 'prob'), f'Kaggle kernel andreshzapke/classify-train-on-extended-features {key}', 'npz labels; text sha256 -> train row (checked)')

    # ---------- R1E-09 nakagawaren lgbm (named cols); R1E-14 GLM-5.3 trace features -> our head ----------
    t = pd.read_csv(KG / 'nakagawaren0805__nllm-lgbm-r005-oof/lgbm_r005_oof_proba.csv'); r = by_id(t.id.astype(str), ids); X = np.zeros((N, 18)); X[r] = t[LABELS].values
    put('nk_lgbm_r005', 'R1E-09', *to_lp(X, LABELS, LABELS, 'prob'), 'Kaggle nakagawaren0805/nllm-lgbm-r005-oof lgbm_r005_oof_proba.csv', 'named columns')
    head('nk_glm53', 'R1E-14', feat_table(pd.read_csv(KG / 'nakagawaren0805__nllm-glm-logits-train/glm53_train_part000_features.csv'))[0], 'nakagawaren0805 glm53_train_part000_features.csv')

    # ---------- R1E-11 ernestorafaelperez DeBERTa-v3-large (label_mapping.json; row order = train) ----------
    D = KG / 'ernestorafaelperez__ntl-deberta-v3-large-5fold-apex'; mp = pd.read_json(D / 'label_mapping.json', typ='series')['model2id']
    lab = [k for k, v in sorted(mp.items(), key=lambda kv: kv[1])]
    put('er_deb_gauss', 'R1E-11', *to_lp(np.load(D / 'oof_probs_gaussian_d128.npy').astype(np.float64), lab, LABELS, 'prob'), 'ernestorafaelperez oof_probs_gaussian_d128.npy', 'label_mapping.json')
    put('er_deb_logits', 'R1E-11', *to_lp(np.load(D / 'oof_logits.npy').astype(np.float64), lab, LABELS, 'logit'), 'ernestorafaelperez oof_logits.npy', 'label_mapping.json')

    # ---------- R1E-12 gougou1 4B (2699) / 9B (1619 rows) soft OOF (named p_ cols) ----------
    for nm, f in (('gg_q4b', 'gougou1__ntllm-4b-soft/oof_4b.csv'), ('gg_q9b', 'gougou1__ntllm-9b-softv2/soft_9b_full.csv')):
        t = pd.read_csv(KG / f); r = by_id(t.id.astype(str), ids); X = np.full((N, 18), 1.0 / 18); X[r] = t[['p_' + l for l in LABELS]].values
        rows = np.zeros(N, bool); rows[r] = True; lp, cols, kind = to_lp(X, LABELS, LABELS, 'prob'); lp[~rows] = 0.0
        put(nm, 'R1E-12', lp, cols, kind, f'Kaggle {f}', 'named p_ columns', None, rows)

    # ---------- R1E-16 mahmudulmadu stylometry stack (lora_q14v5/q8v5 = A members, excluded), dedisandoro, liuzt123 ----------
    z = safe_npz(KG / 'k__mahmudulmadu__llm-dna-v2-lora24-qwen3-stylometry-stack/oof_test_predictions.npz'); lab = [str(s) for s in z['labels']]
    assert (np.array(lab)[z['y']] == y_names).all()
    for k in ('affix_svc', 'skeleton_svc', 'style_lgbm', 'tfidf_logreg'):
        put(f'mm_{k}', 'R1E-16', *to_lp(z[f'{k}__oof'].astype(np.float64), lab, LABELS), f'Kaggle kernel mahmudulmadu/llm-dna-v2-... {k}__oof', 'npz labels; y == train', z['folds'])
    z2 = safe_npz(KG / 'k__dedisandoro__ntl-v4c-lora-qwen3-emb-0-6b-reader-device-fix/v4_oof.npz'); assert (np.array(lab)[z2['y']] == y_names).all()
    for k in ('lora', 'tfidf'):
        put(f'ds_{k}', 'R1E-16', *to_lp(z2[f'oof_{k}'], lab, LABELS), f'Kaggle kernel dedisandoro/ntl-v4c-... oof_{k}', 'y == train under mahmudulmadu order (no labels in file; 1.000 match)')
    for s in (43, 44):
        t = pd.read_csv(KG / f'liuzt123__ntllm-c-seed{s}/logs/oof_seed{s}_2699.csv'); r = by_id(t.sample_id.astype(str), ids)
        P = t[[f'prob_{i:02d}' for i in range(18)]].to_numpy(dtype=np.float64); assert (t.y_true.values == y_names[r]).all()
        # label order: the order whose argmax reproduces y_pred (checked == 1.0)
        lab = ALPHA if (np.array(ALPHA)[P.argmax(1)] == t.y_pred.values).mean() > 0.99 else LABELS
        assert (np.array(lab)[P.argmax(1)] == t.y_pred.values).mean() > 0.99
        X = np.zeros((N, 18)); X[r] = P; fo = np.full(N, -1); fo[r] = t.fold.values
        put(f'lz_rob_s{s}', 'R1E-16', *to_lp(X, lab, LABELS, 'prob'), f'Kaggle liuzt123/ntllm-c-seed{s} oof_seed{s}_2699.csv', 'order reproducing y_pred', fo)
    return C


TEXTS = pd.read_csv(ROOT / 'data/name-that-llm/train.csv').text.values
