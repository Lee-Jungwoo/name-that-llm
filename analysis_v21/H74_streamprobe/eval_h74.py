"""v21-H74 judge of probe P (design 5c5e1b2 1.1장), on our server from the kernel output folder (probe/).
  1  INT4 pass <= 1,800 s          2  Flash exit 0, >= 50 rows after shrink, inside the 4,500 s wall
  3  XT vs siddhant pb_train_int4_d9 on the same ids: every non-constant column Spearman >= 0.98, glm53:* |mean diff| <= 0.1 SD
  4  GLM binary BA (true GLM rows, glm-5.3 vs flash argmax) of an honest 5-group cross-fit (fit without the group's ids) >= 0.90
    OMP_NUM_THREADS=1 PYTHONPATH=<lightgbm> nice -n 10 out/venv_torch/venv/bin/python analysis_v21/H74_streamprobe/eval_h74.py <probe dir> [--self-check]
--self-check replaces XT by the siddhant rows themselves (dry-run positive control: 3 must pass, 4 = the reference line).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
MODS = ROOT / 'analysis_v21/H56_kimint4/mods'
SID = ROOT / 'out/v21/H35/ext/sidd_code/pb_train_int4_d9.parquet'; SPEC = ROOT / 'out/v20/H5/pb115_public/spec.json'
TRAIN = ROOT / 'data/name-that-llm/train.csv'
T1, MIN_ROWS, SP, MD, BA = 1800.0, 50, 0.98, 0.10, 0.90


def ba_bin(y, pred):
    return float(np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('probe'); ap.add_argument('--self-check', action='store_true'); ap.add_argument('--json', default='')
    a = ap.parse_args(); P = Path(a.probe)
    sys.path.insert(0, str(MODS))
    import lightgbm
    _L = lightgbm.LGBMClassifier

    class L1(_L):   # one thread on the shared server; same model otherwise
        def __init__(self, **kw):
            kw['n_jobs'] = 1; super().__init__(**kw)
    lightgbm.LGBMClassifier = L1
    import v1_stage as V
    rep = json.loads((P / 'report.json').read_text())
    spec = json.loads(SPEC.read_text()); cols = spec['features_54'] + spec['features_61']
    tr = pd.read_csv(TRAIN, dtype={'id': str}); labels = sorted(tr.model.unique())
    sd = pd.read_parquet(SID).set_index('id').loc[tr.id]
    X = sd[cols].to_numpy(np.float64); y = tr.model.map({l: i for i, l in enumerate(labels)}).to_numpy()
    res = dict(status=rep.get('status'), driver_exit=rep.get('driver_exit'), reason=rep.get('streamed_reason'), self_check=a.self_check)
    # 1 / 2
    t_int4 = rep.get('int4_seconds'); res['int4_seconds'] = t_int4; res['flash_seconds'] = rep.get('flash_seconds'); res['fit_s'] = rep.get('fit_s')
    res['requested'] = rep.get('requested'); res['n_kept'] = rep.get('n_kept'); res['text_tokens'] = rep.get('text_tokens')
    c1 = t_int4 is not None and t_int4 <= T1
    c2 = rep.get('status') == 'paired_complete' and rep.get('driver_exit') in (0, '0') and (rep.get('n_kept') or 0) >= MIN_ROWS
    res['c1'] = c1; res['c2'] = c2
    print(f"1 INT4 pass {t_int4} s (<= {T1:.0f}) -> {'PASS' if c1 else 'FAIL'}")
    print(f"2 status {rep.get('status')} | driver exit {rep.get('driver_exit')} | kept {rep.get('n_kept')} of requested {rep.get('requested')} "
          f"| Flash {rep.get('flash_seconds')} s | reason {str(rep.get('streamed_reason'))[:200]} -> {'PASS' if c2 else 'FAIL'}")
    # 3
    pos = {i: k for k, i in enumerate(tr.id)}
    if (P / 'XT.npy').exists() and (P / 'ids_kept.txt').exists():
        kept = (P / 'ids_kept.txt').read_text().split(); XT = np.load(P / 'XT.npy'); assert XT.shape == (len(kept), 115), XT.shape
        idx = np.array([pos[i] for i in kept]); Xk = X[idx]
        if a.self_check:
            XT = Xk.copy()
        sdv = X.std(0); const = sdv == 0
        rho = np.array([np.nan if const[j] else spearmanr(XT[:, j], Xk[:, j]).correlation for j in range(115)])
        md = np.abs((XT - Xk).mean(0)) / np.where(const, 1, sdv)
        g = np.array([c.startswith('glm53:') for c in cols])
        bad_r = [(cols[j], round(float(rho[j]), 4)) for j in np.argsort(np.nan_to_num(rho, nan=9)) if not const[j] and not rho[j] >= SP]
        bad_m = [(cols[j], round(float(md[j]), 3)) for j in np.where(g & (md > MD))[0]]
        c3 = not bad_r and not bad_m
        res.update(c3=c3, rho_min=float(np.nanmin(rho)), rho_median=float(np.nanmedian(rho)), n_const=int(const.sum()), bad_rho=bad_r[:40], bad_mean=bad_m[:40],
                   glm53_md_max=float(md[g].max()), rho_by_col={cols[j]: (None if const[j] else round(float(rho[j]), 4)) for j in range(115)})
        print(f'3 columns {115 - const.sum()} non-constant | Spearman min {np.nanmin(rho):.4f} median {np.nanmedian(rho):.4f} | below {SP}: {len(bad_r)} '
              f'{bad_r[:8]} | glm53 mean diff max {md[g].max():.3f} SD, above {MD}: {len(bad_m)} {bad_m[:8]} -> {"PASS" if c3 else "FAIL"}')
        # 4: honest cross-fit over the probe ids (groups fixed by seed 0 on rows_h74 order)
        probe = (HERE / 'rows_h74.txt').read_text().split(); grp = dict(zip(probe, np.random.RandomState(0).permutation(len(probe)) % 5))
        g53, gf = labels.index('glm-5.3'), labels.index('glm-5.3-flash')
        llT = np.zeros((len(kept), 18)); llX = np.zeros((len(kept), 18)); kg = np.array([grp[i] for i in kept])
        for f in range(5):
            m = kg == f
            if not m.any():
                continue
            out_ids = {i for i in probe if grp[i] == f}; tr_m = np.array([i not in out_ids for i in tr.id])
            both = V.predict_pb115(X[tr_m], y[tr_m], np.vstack([XT[m], Xk[m]]), 18)
            llT[m], llX[m] = both[:m.sum()], both[m.sum():]
            print(f'  4 group {f}: fit {tr_m.sum()} rows, predict {m.sum()}', flush=True)
        yk = y[idx]; gm = np.isin(yk, [g53, gf])
        pt = np.where(llT[gm][:, g53] >= llT[gm][:, gf], g53, gf); px = np.where(llX[gm][:, g53] >= llX[gm][:, gf], g53, gf)
        b4, bx = ba_bin(yk[gm], pt), ba_bin(yk[gm], px)
        fam = lambda ll: float(np.mean((np.exp(ll[:, [g53, gf]]).sum(1) > 0.5) == gm))
        c4 = b4 >= BA
        res.update(c4=c4, ba_glm_bin=b4, ba_glm_bin_ref_sidd=bx, n_glm=int(gm.sum()), fam_acc_xt=fam(llT), fam_acc_ref=fam(llX),
                   ba18_xt=float(np.mean([np.mean(llT[yk == c].argmax(1) == c) for c in np.unique(yk)])),
                   ba18_ref=float(np.mean([np.mean(llX[yk == c].argmax(1) == c) for c in np.unique(yk)])))
        print(f'4 GLM binary BA (cross-fit, {gm.sum()} true GLM rows) XT {b4:.4f} | reference siddhant X {bx:.4f} | GLM-family acc XT {res["fam_acc_xt"]:.4f} '
              f'ref {res["fam_acc_ref"]:.4f} -> {"PASS" if c4 else "FAIL"}')
    elif (P / 'int4_scores.npz').exists():
        # design 1.1: Flash failed -> 3 on the glm53:* single columns rebuilt from the INT4 scores only; 4 not measurable
        from features import one
        from v1_token_features import _single_extra
        with np.load(P / 'int4_scores.npz') as o:
            vals, off = o['scores'].astype(np.float64), o['offsets']
        vals[:, :3] = np.round(vals[:, :3], 5)
        n = len(off) - 1; ids_q = (HERE / 'rows_h74.txt').read_text().split()[:n]; text = tr.set_index('id').text.fillna('').astype(str)
        rows = []
        for j, i in enumerate(ids_q):
            sg = vals[off[j]:off[j + 1]]; r = {f'glm53:{k}': v for k, v in one(sg, len(text[i])).items()}; r.update(_single_extra(sg, 'glm53')); rows.append(r)
        F = pd.DataFrame(rows); gc = [c for c in cols if c in F.columns]
        idx = np.array([pos[i] for i in ids_q]); Xk = sd[gc].to_numpy(np.float64)[idx]; XT = F[gc].to_numpy(np.float64)
        sdv = sd[gc].to_numpy(np.float64).std(0); const = sdv == 0
        rho = np.array([np.nan if const[j] else spearmanr(XT[:, j], Xk[:, j]).correlation for j in range(len(gc))])
        md = np.abs((XT - Xk).mean(0)) / np.where(const, 1, sdv)
        bad_r = [(gc[j], round(float(rho[j]), 4)) for j in range(len(gc)) if not const[j] and not rho[j] >= SP]
        bad_m = [(gc[j], round(float(md[j]), 3)) for j in np.where(md > MD)[0]]
        res.update(c3=not bad_r and not bad_m, c4=None, int4_only_cols=len(gc), rho_min=float(np.nanmin(rho)), bad_rho=bad_r, bad_mean=bad_m)
        print(f'3 (INT4 only, {len(gc)} glm53 columns, {n} rows) Spearman min {np.nanmin(rho):.4f} | bad {bad_r[:8]} | mean {bad_m[:8]} -> {"PASS" if res["c3"] else "FAIL"}; 4 not measurable')
    else:
        res.update(c3=None, c4=None)
        print('3/4 no XT and no INT4 scores (the driver did not reach them)')
    i_ = not (c1 and c2); ii = res.get('c3') is False or res.get('c4') is False
    res['verdict'] = 'PASS' if (c1 and c2 and res.get('c3') and res.get('c4')) else ' + '.join(s for s, f in (('(i) time', i_), ('(ii) features', ii)) if f) or 'undetermined'
    print('H74 VERDICT', res['verdict'], flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, default=str))


if __name__ == '__main__':
    main()
