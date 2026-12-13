"""v21-H62 candidate loaders (design 2a94703). Every public OOF -> (lp, rows, fold, cols, note):
  lp   (N, 18) log-probabilities in train.csv row order / ntl_eval.LABELS column order (family readers: only `cols` filled, others 0)
  rows bool (N,) rows that carry a prediction; fold int (N,) producer fold (-1 unknown) ; cols list of LABELS indices (None = all 18).
No downloaded code is run. npz/npy are read with allow_pickle=False; object (string) arrays inside npz are read with a
restricted unpickler that only allows numpy array reconstruction (no arbitrary globals).
"""
import io, json, pickle, zipfile, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DL = ROOT / 'out/v21/H62/dl'
WC = DL / 'hf_wc'; KG = DL / 'kg'; YA = DL / 'hf_yauwes/checkpoints'
ALPHA = sorted(['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5', 'gemini-3.1-pro-preview', 'gemini-3.6-flash',
                'gemini-3.7-flash', 'gemini-3.8-flash', 'glm-5.3', 'glm-5.3-flash', 'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra',
                'kimi-k3', 'qwen3.8-max'])


class _SafeU(pickle.Unpickler):
    OK = {('numpy.core.multiarray', '_reconstruct'), ('numpy._core.multiarray', '_reconstruct'), ('numpy', 'ndarray'), ('numpy', 'dtype'),
          ('numpy.core.multiarray', 'scalar'), ('numpy._core.multiarray', 'scalar'), ('builtins', 'str')}

    def find_class(self, mod, name):
        if (mod, name) in self.OK:
            return super().find_class(mod, name)
        raise pickle.UnpicklingError(f'blocked global {mod}.{name}')


def safe_npz(path):
    out = {}
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            b = io.BytesIO(z.read(n)); ver = np.lib.format.read_magic(b)
            shape, fo, dt = (np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0)(b)
            if dt.hasobject:
                a = _SafeU(b).load()
            else:
                b.seek(0); a = np.lib.format.read_array(b, allow_pickle=False)
            out[n[:-4] if n.endswith('.npy') else n] = a
    return out


def lsm(x):
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def kind_of(X):
    return 'prob' if X.min() >= 0 and np.allclose(X.sum(1), 1, atol=2e-3) else 'logit'


def to_lp(X, lab, LABELS, kind=None):
    """X columns named by lab (subset of LABELS allowed) -> (N,18) lp with only those columns filled + cols idx."""
    X = np.asarray(X, dtype=np.float64); kind = kind or kind_of(X)
    if kind == 'prob':
        L = np.log(np.clip(X / X.sum(1, keepdims=True), 1e-7, 1))
    else:
        L = lsm(X)
    cols = [LABELS.index(l) for l in lab if l in LABELS]; keep = [i for i, l in enumerate(lab) if l in LABELS]
    out = np.zeros((len(X), 18)); out[:, cols] = L[:, keep]
    if len(cols) < 18:                                 # family reader: renormalise over its own classes (drops e.g. OTHER)
        out[:, cols] = lsm(out[:, cols])
    return out, (None if len(cols) == 18 else cols), kind


def by_id(df_ids, ids):
    pos = {s: i for i, s in enumerate(ids)}; r = np.array([pos[str(s)] for s in df_ids]); return r


def wc_fold(exp, X5, N):
    """fold map from winterandchaiyun per-fold files: rows of fold-k array matched to the 5-fold array."""
    D = WC / exp; fold = np.full(N, -1)
    for stem in ('oof_logits_fold', 'oof_probs_fold'):
        fs = [D / f'{stem}{k}.npy' for k in range(5)]
        if all(f.exists() for f in fs):
            ref = np.load(D / (stem.replace('_fold', '_5fold') + '.npy'), allow_pickle=False)
            key = {ref[i].tobytes(): i for i in range(N)}
            for k, f in enumerate(fs):
                a = np.load(f, allow_pickle=False)
                for row in a:
                    i = key.get(row.tobytes())
                    if i is not None: fold[i] = k
            return fold
    return fold


def load_all(LABELS, ids, y_names):
    """returns dict name -> dict(lp, rows, fold, cols, kind, src, lab_src)."""
    N = len(ids); C = {}
    allr = np.ones(N, bool)

    def put(name, lp, cols, kind, src, lab_src, fold=None, rows=None):
        C[name] = dict(lp=lp, cols=cols, kind=kind, src=src, lab_src=lab_src, fold=np.full(N, -1) if fold is None else fold, rows=allr if rows is None else rows)

    # --- winterandchaiyun HF 18-way (row order = train.csv: exp60d parquet id / exp74 oof_ids checked in fmt) ---
    for name, exp, f in (('wc_exp73_genlm', 'exp73_latefork_genlm_qwen3_8b_2xt4', 'oof_logits_5fold.npy'),
                         ('wc_exp61b_q35_9b', 'exp61b_qwen35_9b_l4', 'oof_probs_5fold.npy'),
                         ('wc_exp57c_glm4_9b', 'exp57c_glm4_9b_v2_2xt4', 'oof_probs_5fold.npy'),
                         ('wc_exp60d_gemma4_12b', 'exp60d_gemma4_12b_v2_colab_l4', 'oof_probs_5fold.npy'),
                         ('wc_exp71b_resid36', 'exp71b_prompt_invariant_residual_qwen3_8b_2xt4', 'oof_probs_5fold.npy'),
                         ('wc_exp66_modernbert', 'exp66_modernbert_large_v2_colab_l4', 'oof_logits_5fold.npy'),
                         ('wc_exp67_deberta', 'exp67_deberta_v3_large_v2_2xt4', 'oof_logits_5fold.npy'),
                         ('wc_exp69_electra', 'exp69_electra_large_v2_2xt4', 'oof_logits_5fold.npy')):
        D = WC / exp; X = np.load(D / f, allow_pickle=False)
        mf = D / 'meta.json'
        if mf.exists():
            m = json.loads(mf.read_text()); lab = m.get('labels') or m.get('cfg', {}).get('labels'); ls = 'meta.json labels'
        else:
            lab = ALPHA; ls = 'no meta (exp60d): parquet prob_ columns order'
            if exp.startswith('exp60d'):
                p = pd.read_parquet(D / 'oof_preds.parquet'); lab = [c[5:] for c in p.columns if c.startswith('prob_')]
                assert (by_id(p.id, ids) == np.arange(N)).all()
        lp, cols, kind = to_lp(X, lab, LABELS)
        fold = wc_fold(exp, X, N)
        if exp.startswith('exp60d'):
            fold = pd.read_parquet(D / 'oof_preds.parquet').fold.values.astype(int)
        put(name, lp, cols, kind, f'HF winterandchaiyun/ntl-colab-checkpoints {exp}/{f}', ls, fold)
    # exp68 standalone18 + exp70b/c joint (same producer, no labels in file -> producer meta order = alphabetical)
    D = WC / 'exp68_multifamily_lmhead_trajectory'
    put('wc_exp68_standalone18', *to_lp(np.load(D / 'oof_standalone18.npy', allow_pickle=False), ALPHA, LABELS), 'HF wc exp68/oof_standalone18.npy', 'producer order (alphabetical, other wc meta)')
    m68 = json.loads((D / 'metrics.json').read_text())['gates']
    for g, f in (('google_flash', 'oof_gate_google_flash.npy'), ('gpt56', 'oof_gate_gpt56.npy'), ('glm_fable', 'oof_gate_glm_fable.npy')):
        X = np.load(D / f, allow_pickle=False); lab = m68[f'gate_{g}']['classes']; assert X.shape[1] == len(lab)
        put(f'wcF_exp68_gate_{g}', *to_lp(X, lab, LABELS), f'HF wc exp68/{f}', 'metrics.json gates classes (OTHER dropped)')
    for exp in ('exp70b_4096d_pred_residual', 'exp70c_pred_residual_wave2'):
        for f in ('oof_joint_super', 'oof_joint_mahal') + (('oof_mahal_olmo2_7b',) if exp.startswith('exp70c') else ()):
            put(f'wc_{exp[:6]}_{f[4:]}', *to_lp(np.load(WC / exp / f'{f}.npy', allow_pickle=False), ALPHA, LABELS), f'HF wc {exp}/{f}.npy', 'producer order (alphabetical)')
    # family readers with parquet (named columns, id, fold)
    for name, exp, f in (('wcF_exp74b_gem3_supcon', 'exp74b_gemini_3way_masked_supcon_gemma4_12b_l4', 'oof_preds_all2699_3way.parquet'),
                         ('wcF_exp74_gem3_ce', 'exp74_gemini_flash_3way_gemma4_12b_l4', 'oof_preds_all2699_3way.parquet'),
                         ('wcF_exp75_gpt4', 'exp75_openai_4way_qwen35_9b_warmstart_l4', 'oof_full34k_all2699_4way.parquet'),
                         ('wcF_exp75b_gpt4_supcon', 'exp75b_openai_4way_supcon_qwen35_9b_l4', 'oof_full34k_all2699_4way.parquet')):
        p = pd.read_parquet(WC / exp / f); r = by_id(p.id, ids); lab = [c[6:] for c in p.columns if c.startswith('logit_')]
        X = np.zeros((N, len(lab))); X[r] = p[[f'logit_{l}' for l in lab]].values; fo = np.full(N, -1); fo[r] = p.fold.values
        put(name, *to_lp(X, lab, LABELS, 'logit'), f'HF wc {exp}/{f}', 'parquet logit_ columns', fo)
    for name, exp, f in (('wcF_exp80_kimi7', 'exp80_kimi_boundary_7way_qwen3_8b_2xt4', 'oof_logits_all2699_7way.npy'),
                         ('wcF_exp85_mbert_fgk4', 'exp85_modernbert_fable_glm_kimi_4way_2xt4', 'oof_logits_all2699_4way.npy'),
                         ('wcF_exp86_deb_fgk4', 'exp86_deberta_v3_fable_glm_kimi_4way_2xt4', 'oof_logits_all2699_4way.npy')):
        lab = json.loads((WC / exp / 'metrics.json').read_text())['classes']; X = np.load(WC / exp / f, allow_pickle=False); assert X.shape[1] == len(lab)
        put(name, *to_lp(X, lab, LABELS, 'logit'), f'HF wc {exp}/{f}', 'metrics.json classes')

    # --- jingjiehuang88 wave7 (bundle_manifest classes; train_csv_sha256 checked in fmt) ---
    J7 = KG / 'jingjiehuang88__ntllm-wave7-a100-multidepth/ntllm_wave7_a100_multidepth'
    cls = json.loads((J7 / 'bundle_manifest.json').read_text())['classes']
    for c in ('modernbert_large', 'deberta_v3_large', 'qwen3_4b_l24', 'qwen3_1_7b_l24', 'qwen3_0_6b_l24', 'qwen25_0_5b_l24'):
        put(f'jj_{c}', *to_lp(np.load(J7 / f'champion_{c}/oof_plain_probs.npy', allow_pickle=False), cls, LABELS), f'Kaggle jingjiehuang88/ntllm-wave7-a100-multidepth champion_{c}/oof_plain_probs.npy', 'bundle_manifest classes')
    t = safe_npz(J7 / 'teacher_wave7_oof.npz'); r = by_id(t['ids'], ids); X = np.zeros((N, 18)); X[r] = t['super_teacher_logits']
    put('jj_teacher_wave7', *to_lp(X, [str(s) for s in t['classes']], LABELS, 'logit'), 'jj teacher_wave7_oof.npz super_teacher_logits', 'npz classes')

    def csv_named(name, f, src, prefix='', idcol='id', foldcol='fold'):
        d = pd.read_csv(f); r = by_id(d[idcol].astype(str), ids); lab = [l for l in LABELS if f'{prefix}{l}' in d.columns]; assert len(lab) == 18, (f, lab)
        X = np.zeros((N, 18)); X[r] = d[[f'{prefix}{l}' for l in lab]].values; fo = np.full(N, -1)
        if foldcol in d.columns: fo[r] = d[foldcol].values
        put(name, *to_lp(X, lab, LABELS), src, 'csv named columns', fo)
    E = KG / 'emmanuelocheme__ntl-oof-mistral-olmo-lora'
    csv_named('em_mistral7b', E / 'oof_mistral7b.csv', 'Kaggle emmanuelocheme/ntl-oof-mistral-olmo-lora oof_mistral7b.csv')
    csv_named('em_olmo2_7b', E / 'oof_olmo2_7b.csv', 'Kaggle emmanuelocheme/ntl-oof-mistral-olmo-lora oof_olmo2_7b.csv')
    A = KG / 'antopil__ntl-oof-anto-pil'
    for f in ('oof_tfidf_svm', 'oof_llama3_8b_lora', 'oof_qwen3_8b_lora', 'oof_qwen3_14b_lora'):
        csv_named(f'ap_{f[4:]}', A / f'{f}.csv', f'Kaggle antopil/ntl-oof-anto-pil {f}.csv')
    R = KG / 'ruifspinto__ntl-exp020-oof'
    for f in ('linear', 'modernbert'):
        csv_named(f'rs_exp020_{f}', R / f'exp020_offsets_blend_{f}_oof.csv', f'Kaggle ruifspinto/ntl-exp020-oof exp020_offsets_blend_{f}_oof.csv', prefix='pred_')
    P = KG / 'petertony25__ntl-e15-artifacts/E15_Linguistic_Fingerprinting'
    csv_named('pt_e15_lf', P / 'e15_lf_oof_probabilities.csv', 'Kaggle petertony25/ntl-e15-artifacts e15_lf_oof_probabilities.csv', prefix='E15::', foldcol='outer_fold')
    P = KG / 'petertony25__ntl-e16-artifacts/E16_Multilayer_deberta_v3_base'
    csv_named('pt_e16_mldeb', P / 'e16_oof_probabilities.csv', 'Kaggle petertony25/ntl-e16-artifacts e16_oof_probabilities.csv', prefix='E16::', foldcol='outer_fold')
    # arumpuri model2 DeBERTa typo
    AR = KG / 'arumpuri__ntl-model2-v1'; m = json.loads((AR / 'deberta_meta.json').read_text())
    lab = m.get('labels') or m.get('classes') or m.get('label_names')
    fo = np.load(AR / 'oof_deberta_v3_large_fold_id.npy', allow_pickle=False).astype(int)
    put('ar_deberta_typo', *to_lp(np.load(AR / 'oof_deberta_v3_large_logits.npy', allow_pickle=False), lab, LABELS, 'logit'), 'Kaggle arumpuri/ntl-model2-v1 oof_deberta_v3_large_logits.npy', 'deberta_meta.json labels', fo)
    # zhurunda
    Z = KG / 'zhurunda__name-that-llm-5fold-midlayer-qlora-oofs'
    for nm, f in (('zr_llama8_mid', 'oof_llama8_midlayer_v2_5f.npz'), ('zr_q8_mid', 'oof_q8_midlayer_v4_5f.npz')):
        z = np.load(Z / f, allow_pickle=False); lp, cols, kind = to_lp(z['logits'], [str(s) for s in z['labels']], LABELS, 'logit')
        put(nm, lp, cols, kind, f'Kaggle zhurunda/... {f}', 'npz labels', rows=z['evaluated_mask'].astype(bool))
    z = safe_npz(Z / 'oof_m02_open_pool_tfidf.npz'); r = by_id(z['ids'], ids); X = np.full((N, 18), 1 / 18); X[r] = z['oof_probs']
    put('zr_m02_tfidf', *to_lp(X, ALPHA, LABELS), 'Kaggle zhurunda/... oof_m02_open_pool_tfidf.npz oof_probs', 'eval_5fold_blend.py: sorted(train.model)')
    # ozertuu tokattn (train.parquet gives row order + fold; label order: sorted - checked by G0)
    O = KG / 'ozertuu__ntl-recovery-frozen-cv-20261025'; tp = pd.read_parquet(O / 'train.parquet'); r = by_id(tp.id, ids)
    for f in ('tokattn_deb', 'tokattn_q35', 'tokattn_q8l22', 'lora24s7'):
        X0 = np.load(O / f'oof_{f}.npy', allow_pickle=False); X = np.zeros_like(X0); X[r] = X0; fo = np.full(N, -1); fo[r] = tp.fold.values
        put(f'oz_{f}', *to_lp(X, ALPHA, LABELS), f'Kaggle ozertuu/ntl-recovery-frozen-cv-20261025 oof_{f}.npy', 'none in file: alphabetical (G0 checks)', fo)
    # verracodeguacas PRISM (rows.parquet id_sha256 -> train order; folds.csv)
    V = KG / 'verracodeguacas__name-that-llm-prism-feature-atlas'; rw = pd.read_parquet(V / 'rows.parquet')
    h = {hashlib.sha256(s.encode()).hexdigest(): i for i, s in enumerate(ids)}; r = np.array([h.get(s, -1) for s in rw.id_sha256])
    fd = pd.read_csv(V / 'folds.csv'); z = np.load(V / 'oof_probabilities.npz', allow_pickle=False)
    for k in ('qwen_8b_style_lr', 'style_lr'):
        X = np.zeros((N, 18)); fo = np.full(N, -1)
        if (r >= 0).all():
            X[r] = z[k]; fo[r[fd.row.values]] = fd.fold5.values
        put(f'vg_{k}', *to_lp(X if (r >= 0).all() else z[k], ALPHA, LABELS), f'Kaggle verracodeguacas/name-that-llm-prism-feature-atlas oof_probabilities.npz {k}',
            'none in file: alphabetical; rows via id_sha256' if (r >= 0).all() else 'id_sha256 not matched: file order', fo)
    # yauwes HF (no ids / labels / folds in file)
    for f, k in (('stage3_gbdt_zoo_oof.npz', 'oof_gbdt_blend'), ('stage3_6view_sparse_oof.npz', 'oof_blend_sparse')):
        put(f'ya_{k[4:]}', *to_lp(np.load(YA / f, allow_pickle=False)[k], ALPHA, LABELS), f'HF yauwes/name-that-llm-sota-artifacts checkpoints/{f} {k}', 'none in file: alphabetical, train order (G0 checks)')
    # amanatar cleavage
    M = KG / 'amanatar__ntl-cleavage-crystallography-bank'; lab = json.loads((M / 'cleavage_metadata.json').read_text())['labels']
    put('am_cleavage', *to_lp(np.load(M / 'oof_cleavage_2699x18.npz', allow_pickle=False)['oof'], lab, LABELS), 'Kaggle amanatar/ntl-cleavage-crystallography-bank oof_cleavage_2699x18.npz', 'cleavage_metadata labels; train order')
    # shivanshbali47 grouped cv
    S = safe_npz(KG / 'shivanshbali47__name-that-llm-session-backup/artifacts/qwen3_grouped_cv_oof.npz')
    lab = [str(s) for s in S['class_names']]
    put('sb_champ_qmid_w005', *to_lp(S['oof_baseline_plus_qwen_middle_w005_C9'], lab, LABELS), 'Kaggle shivanshbali47/name-that-llm-session-backup qwen3_grouped_cv_oof.npz oof_baseline_plus_qwen_middle_w005_C9 (producer champion manifest)', 'npz class_names; train order (y_true checked)')
    C['_sb_y'] = S['y_true']

    # ===== R3 agy 13:08 cards (S1 13:1x) =====
    DN = KG / 'dnghoic__ntl-fulldepth-5fold-v2'
    for m in ('qwen3_14b', 'qwen35_9b', 'gemma4_12b', 'llama31_8b'):
        z = np.load(DN / m / 'oof_predictions.npz', allow_pickle=False); r = by_id(z['ids'], ids); X = np.zeros((N, 18)); X[r] = z['oof_plain']
        put(f'dn_{m}', *to_lp(X, [str(s) for s in z['labels']], LABELS), f'Kaggle dnghoic/ntl-fulldepth-5fold-v2 {m}/oof_predictions.npz oof_plain', 'npz labels; ids')
    for nm, d, m in (('ak_cl8_gemma3_4b', 'aikhmelnytskyy__name-that-llm-cl8-gemma3-4b-lora24-tpu-dataset', 'gemma3_4b'),
                     ('ak_cl7_olmo2_7b', 'aikhmelnytskyy__name-that-llm-cl7-olmo2-7b-stage2-dataset', 'olmo2_7b'),
                     ('ak_cl6_llama32_3b', 'aikhmelnytskyy__name-that-llm-cl6-llama3b-lora24-tpu-dataset', 'llama32_3b')):
        z = np.load(KG / d / f'ntl_cl6_tpu/{m}/oof.npz', allow_pickle=False)
        assert (np.array(ALPHA)[z['y']] == np.asarray(y_names)).all(), f'{m} y != train (alphabetical)'
        for st in ('stage2', 'stage1'):
            put(f'{nm}_s{st[-1]}', *to_lp(z[st], ALPHA, LABELS), f'Kaggle {d.replace("__", "/")} ntl_cl6_tpu/{m}/oof.npz {st}', 'y int == alphabetical index of train labels (checked)', z['fold'].astype(int))
    PV = KG / 'pierrevanvolsem__name-that-llm-final-models'
    for nm, f in (('pv_q35_0p8b_full', 'oof_probs_Qwen__Qwen3.5-0.8B_full_poolmean.csv'), ('pv_q35_4b_lora16', 'oof_probs_Qwen__Qwen3.5-4B_lora16_poolmean.csv'), ('pv_linear_ext_regen', 'oof_probs_linear_ext_regen.csv')):
        csv_named(nm, PV / f, f'Kaggle pierrevanvolsem/name-that-llm-final-models {f}')
    LY = KG / 'liuyihuileo__ntl-qwen8-external-oof-inputs'
    z = safe_npz(LY / 'qwen27_oof.npz'); lab = [str(s) for s in z['labels']]; L = lsm(z['logits'].astype(np.float64)); a = np.asarray(z['article_ids']).astype(str)
    pos = {s: i for i, s in enumerate(ids)}; X = np.zeros((N, 18)); cnt = np.zeros(N); ri = np.array([pos[s] for s in a]); np.add.at(X, ri, L); np.add.at(cnt, ri, 1)
    rows = cnt > 0; X[rows] /= cnt[rows, None]
    put('ly_qwen27_sentmean', *to_lp(X, lab, LABELS, 'logit'), 'Kaggle liuyihuileo/ntl-qwen8-external-oof-inputs qwen27_oof.npz (sentence lsm mean per article)', 'npz labels; article_ids', rows=rows)
    z = safe_npz(LY / 'modernbert_oof.npz'); ri = np.array([pos[s] for s in np.asarray(z['article_ids']).astype(str)]); X = np.zeros((N, 18)); X[ri] = z['logits']; rows = np.zeros(N, bool); rows[ri] = True
    fo = np.full(N, -1); fo[ri] = z['folds']
    put('ly_modernbert', *to_lp(X, [str(s) for s in z['labels']], LABELS, 'logit'), 'Kaggle liuyihuileo/... modernbert_oof.npz', 'npz labels; article_ids', fo, rows=rows)
    P = KG / 'petertony25__ntl-e14-artifacts/E14_Artifacts/E14v2'
    csv_named('pt_e14v2', P / 'e14_v2_oof_probabilities.csv', 'Kaggle petertony25/ntl-e14-artifacts E14v2/e14_v2_oof_probabilities.csv', prefix='E14v2::', foldcol='outer_fold')
    z = np.load(KG / 'petertony25__ntl-e05-artifacts/E05v2_SharedPromptGaussian/e05_v2_oof_matrices.npz', allow_pickle=False); r = by_id(z['ids'], ids)
    for k in ('shared_prompt_gaussian_recovered_legacy', 'raw_diag_gaussian'):
        X = np.zeros((N, 18)); X[r] = z[f'probabilities__{k}']; fo = np.full(N, -1); fo[r] = z['outer_fold']
        put(f'pt_e05_{k[:20]}', *to_lp(X, [str(s) for s in z['classes']], LABELS), f'Kaggle petertony25/ntl-e05-artifacts e05_v2_oof_matrices.npz probabilities__{k}', 'npz classes; ids', fo)
    for v in ('a', 'b'):
        z = safe_npz(KG / f'adityashukla1908__ntl-q8pool/q8pool/q8pool_{v}/holdout.npz'); ri = np.array([pos[str(s)] for s in z['ids']]); X = np.zeros((N, 18)); X[ri] = z['lp']
        rows = np.zeros(N, bool); rows[ri] = True; fo = np.full(N, -1); fo[ri] = 0
        put(f'as_q8pool_{v}', *to_lp(X, ALPHA, LABELS, 'logit'), f'Kaggle adityashukla1908/ntl-q8pool q8pool_{v}/holdout.npz lp (540 rows)', 'y int == alphabetical index (checked in fmt)', fo, rows=rows)
    return C
